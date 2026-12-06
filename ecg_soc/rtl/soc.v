// ============================================================================
// ECG SoC: PicoRV32 (RV32IM) + ONE shared memory + Pan-Tompkins accelerator + UART
//
// Memory map (docs/integration_plan.md)
//   0x0000_0000  128 KB SHARED MEMORY, true dual port (init: mem/shm_b0..b3.hex)
//                       port A = CPU, port B = accelerators
//                       0x0_0000 program/data/stack (48 KB)   0x0_C000 CNN weight block
//                       0x1_1800 beat descriptors   0x1_2000 R-peak list
//                       0x1_2800 record header      0x1_8000 ECG ring buffer (2 x int16 / word)
//   0x2000_0000         UART  +0 TX data (W) / RX data (R, clears valid)
//                             +4 STATUS  bit0 tx_busy, bit1 rx_valid
//   0x2000_0010         LEDR  (18 bits)     0x2000_0014  LEDG (9 bits)
//   0x2000_0020         ARB_CONFLICTS (R): cycles both port-B masters requested
//   0x3000_0000  8 KB   Pan-Tompkins accelerator registers (see pan_tompkins_accel.v)
//   0x4000_0000  64 B   CNN accelerator registers (cnn/docs/interface_spec.md)
// Step 5.2: port B is driven by shm_arbiter. Master 0 = Pan-Tompkins (reads the packed ECG
//           ring, writes the R-peak list), master 1 = CNN (tied off until step 5.3).
// Step 5.3: CNN accelerator (cnn/rtl) connected as port-B master 1, registers at 0x4000_0000.
// ============================================================================
module soc #(
    parameter CLKS_PER_BIT = 434,
    parameter CNN_P        = 1            // CNN accelerator: parallel MAC lanes (1, 2, 4, 8, 16), step 4
)(
    input         clk,
    input         rst,
    output        uart_tx,
    input         uart_rx,
    output reg [17:0] ledr,
    output reg [8:0]  ledg
);
    //  CPU
    wire        mem_valid, mem_instr;
    reg         mem_ready;
    wire [31:0] mem_addr, mem_wdata;
    wire [3:0]  mem_wstrb;
    reg  [31:0] mem_rdata;

    picorv32 #(
        .ENABLE_COUNTERS(1), .ENABLE_MUL(0), .ENABLE_FAST_MUL(1), .ENABLE_DIV(1), .BARREL_SHIFTER(1),
        .PROGADDR_RESET(32'h0000_0000), .STACKADDR(32'h0000_C000)
    ) cpu (
        .clk(clk), .resetn(~rst), .trap(),
        .mem_valid(mem_valid), .mem_instr(mem_instr), .mem_ready(mem_ready),
        .mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_wstrb(mem_wstrb), .mem_rdata(mem_rdata),
        .mem_la_read(), .mem_la_write(), .mem_la_addr(), .mem_la_wdata(), .mem_la_wstrb(),
        .pcpi_valid(), .pcpi_insn(), .pcpi_rs1(), .pcpi_rs2(),
        .pcpi_wr(1'b0), .pcpi_rd(32'd0), .pcpi_wait(1'b0), .pcpi_ready(1'b0),
        .irq(32'd0), .eoi(), .trace_valid(), .trace_data()
    );

    //  address decode
    wire sel_ram  = mem_addr[31:28] == 4'h0;      // shared memory
    wire sel_io   = mem_addr[31:28] == 4'h2;
    wire sel_acc  = mem_addr[31:28] == 4'h3;
    wire sel_cnn  = mem_addr[31:28] == 4'h4;
    wire access   = mem_valid && !mem_ready;
    wire wr       = |mem_wstrb;

    // ------------- SHARED MEMORY (32K x 32)
    // Four 8-bit lanes, each a TRUE DUAL-PORT RAM (Quartus: M9K, two read/write ports):
    //   port A: CPU, byte-enable writes (sb/sh/sw)      port B: accelerators, word writes
    reg  [7:0] sm0 [0:32767], sm1 [0:32767], sm2 [0:32767], sm3 [0:32767];
    reg  [7:0] qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3;
    wire [31:0] ram_q  = {qa3, qa2, qa1, qa0};    // port A read data
    wire [31:0] shm_qb = {qb3, qb2, qb1, qb0};    // port B read data
    wire [14:0] ra     = mem_addr[16:2];
    wire        ram_we = access && sel_ram && wr;
    wire [14:0] pb_addr;                          // port B address  (from the port-B master)
    wire        pb_we;
    wire [31:0] pb_wdata;
    initial begin
        $readmemh("mem/shm_b0.hex", sm0); $readmemh("mem/shm_b1.hex", sm1);
        $readmemh("mem/shm_b2.hex", sm2); $readmemh("mem/shm_b3.hex", sm3);
    end
    // Coded exactly like the Quartus "True Dual-Port RAM (single clock)" template, so that each
    // lane maps to M9K blocks in true dual-port mode (same-port read-during-write = new data;
    // no reader uses the read data of its own write cycle).
    always @(posedge clk) if (ram_we && mem_wstrb[0]) begin sm0[ra] <= mem_wdata[ 7: 0]; qa0 <= mem_wdata[ 7: 0]; end else qa0 <= sm0[ra];
    always @(posedge clk) if (ram_we && mem_wstrb[1]) begin sm1[ra] <= mem_wdata[15: 8]; qa1 <= mem_wdata[15: 8]; end else qa1 <= sm1[ra];
    always @(posedge clk) if (ram_we && mem_wstrb[2]) begin sm2[ra] <= mem_wdata[23:16]; qa2 <= mem_wdata[23:16]; end else qa2 <= sm2[ra];
    always @(posedge clk) if (ram_we && mem_wstrb[3]) begin sm3[ra] <= mem_wdata[31:24]; qa3 <= mem_wdata[31:24]; end else qa3 <= sm3[ra];
    always @(posedge clk) if (pb_we) begin sm0[pb_addr] <= pb_wdata[ 7: 0]; qb0 <= pb_wdata[ 7: 0]; end else qb0 <= sm0[pb_addr];
    always @(posedge clk) if (pb_we) begin sm1[pb_addr] <= pb_wdata[15: 8]; qb1 <= pb_wdata[15: 8]; end else qb1 <= sm1[pb_addr];
    always @(posedge clk) if (pb_we) begin sm2[pb_addr] <= pb_wdata[23:16]; qb2 <= pb_wdata[23:16]; end else qb2 <= sm2[pb_addr];
    always @(posedge clk) if (pb_we) begin sm3[pb_addr] <= pb_wdata[31:24]; qb3 <= pb_wdata[31:24]; end else qb3 <= sm3[pb_addr];

    //  port-B arbiter
    wire        pt_req, pt_we, pt_gnt, pt_rvalid;
    wire [14:0] pt_addr;
    wire [31:0] pt_wdata, pt_rdata;
    wire        cnn_req, cnn_we, cnn_gnt, cnn_rvalid;
    wire [14:0] cnn_addr;
    wire [31:0] cnn_wdata, cnn_rdata, arb_conflicts;
    shm_arbiter arb (
        .clk(clk), .rst(rst),
        .m0_req(pt_req), .m0_we(pt_we), .m0_addr(pt_addr), .m0_wdata(pt_wdata),
        .m0_gnt(pt_gnt), .m0_rdata(pt_rdata), .m0_rvalid(pt_rvalid),
        .m1_req(cnn_req), .m1_we(cnn_we), .m1_addr(cnn_addr), .m1_wdata(cnn_wdata),
        .m1_gnt(cnn_gnt), .m1_rdata(cnn_rdata), .m1_rvalid(cnn_rvalid),
        .pb_addr(pb_addr), .pb_we(pb_we), .pb_wdata(pb_wdata), .pb_q(shm_qb),
        .conflicts(arb_conflicts)
    );

    //  Pan-Tompkins accelerator
    wire [31:0] acc_q;
    pan_tompkins_accel accel (
        .clk(clk), .rst(rst),
        .sel(access && sel_acc), .we(wr), .addr(mem_addr[12:0]), .wdata(mem_wdata), .rdata(acc_q),
        .m_req(pt_req), .m_we(pt_we), .m_addr(pt_addr), .m_wdata(pt_wdata),
        .m_gnt(pt_gnt), .m_rdata(pt_rdata), .m_rvalid(pt_rvalid),
        .irq_done()
    );

    //  CNN accelerator (step 3, unchanged)
    wire [31:0] cnn_q;
    cnn_accel #(.P(CNN_P)) cnn (
        .clk(clk), .rst(rst),
        .s_sel(access && sel_cnn), .s_we(wr), .s_addr(mem_addr[5:0]), .s_wdata(mem_wdata), .s_rdata(cnn_q),
        .irq_done(),
        .m_req(cnn_req), .m_we(cnn_we), .m_addr(cnn_addr), .m_wdata(cnn_wdata),
        .m_gnt(cnn_gnt), .m_rdata(cnn_rdata), .m_rvalid(cnn_rvalid)
    );

    //  UART + LEDs
    wire       tx_busy, rx_valid_p;
    wire [7:0] rx_byte;
    reg  [7:0] rx_data;
    reg        rx_valid;
    reg  [31:0] io_q;
    wire io_tx  = access && sel_io && wr && mem_addr[7:0] == 8'h00;
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) utx (.clk(clk), .rst(rst), .start(io_tx),
        .data(mem_wdata[7:0]), .tx(uart_tx), .busy(tx_busy));
    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) urx (.clk(clk), .rst(rst), .rx_in(uart_rx),
        .data(rx_byte), .valid(rx_valid_p));

    always @(posedge clk) begin
        if (rst) begin ledr <= 0; ledg <= 0; rx_valid <= 0; end
        else begin
            if (rx_valid_p) begin rx_data <= rx_byte; rx_valid <= 1; end
            if (access && sel_io && !wr && mem_addr[7:0] == 8'h00) rx_valid <= 0;
            if (access && sel_io && wr && mem_addr[7:0] == 8'h10) ledr <= mem_wdata[17:0];
            if (access && sel_io && wr && mem_addr[7:0] == 8'h14) ledg <= mem_wdata[8:0];
        end
        case (mem_addr[7:0])
            8'h00:   io_q <= {24'd0, rx_data};
            8'h04:   io_q <= {30'd0, rx_valid, tx_busy | io_tx};
            8'h10:   io_q <= ledr;
            8'h14:   io_q <= ledg;
            8'h20:   io_q <= arb_conflicts;
            default: io_q <= 0;
        endcase
    end

    //  bus response (1 wait state)
    reg [4:0] sel_q;
    always @(posedge clk) begin
        mem_ready <= access;               // ready one cycle after request
        sel_q     <= {sel_cnn, sel_acc, sel_io, 1'b0, sel_ram};
    end
    always @(*) begin
        case (1'b1)
            sel_q[0]: mem_rdata = ram_q;
            sel_q[2]: mem_rdata = io_q;
            sel_q[3]: mem_rdata = acc_q;
            sel_q[4]: mem_rdata = cnn_q;
            default:  mem_rdata = 32'd0;
        endcase
    end
endmodule
