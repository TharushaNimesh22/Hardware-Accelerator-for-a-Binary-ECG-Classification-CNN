`timescale 1ns/1ps
// Step 3.5 testbench: fully connected engine
//   LAYER = 1 : fc1  [p3 (512) | qrr (4)] = 516 -> 32, ReLU int8
//   LAYER = 2 : fc2  fc1 (32) -> 2 logits (int16), then argmax -> class (N = 0, ABN = 1)
// For each of the 32 test beats: load the layer input, run, compare with the notebook.
module tb_fc;
    parameter LAYER = 1;
    localparam integer WBLK = 32'h3000;
    localparam integer CIN  = (LAYER == 1) ? 516 : 32;
    localparam integer COUT = (LAYER == 1) ? 32  : 2;
    localparam integer MODE = (LAYER == 1) ? 0   : 2;
    localparam integer POFS = (LAYER == 1) ? 942 : 5134;
    localparam integer WOFS = (LAYER == 1) ? 1006 : 5138;

    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    reg [31:0] img [0:32767];
    reg [7:0]  p3_all [0:32*512-1];
    reg [7:0]  qrr_all [0:32*4-1];
    reg [7:0]  fc1_all [0:32*32-1];
    reg [15:0] lg_all [0:32*2-1];
    reg [7:0]  cls_all [0:31];
    reg [7:0]  inbuf [0:1023];
    reg [15:0] outbuf [0:63];
    initial begin
        $readmemh("cnn/sim/data/shm.hex", img);
        $readmemh("cnn/sim/data/p3_expected.hex", p3_all);
        $readmemh("cnn/sim/data/qrr_expected.hex", qrr_all);
        $readmemh("cnn/sim/data/fc1_expected.hex", fc1_all);
        $readmemh("cnn/sim/data/logits_expected.hex", lg_all);
        $readmemh("cnn/sim/data/class_expected.hex", cls_all);
    end

    reg         start = 0;
    wire        busy, done, out_we;
    wire [12:0] pm_addr_a, pm_addr_b;
    reg  [31:0] pm_q_a, pm_q_b;
    wire [9:0]  in_addr;
    reg  [7:0]  in_q;
    wire [5:0]  out_addr;
    wire [15:0] out_data;
    wire [31:0] cnt_macs;
    cnn_fc dut (.clk(clk), .rst(rst), .start(start), .cin(CIN[9:0]), .cout(COUT[5:0]), .mode(MODE[1:0]),
        .pofs(POFS[12:0]), .wofs(WOFS[12:0]), .busy(busy), .done(done),
        .pm_addr_a(pm_addr_a), .pm_q_a(pm_q_a), .pm_addr_b(pm_addr_b), .pm_q_b(pm_q_b),
        .in_addr(in_addr), .in_q(in_q), .out_we(out_we), .out_addr(out_addr), .out_data(out_data),
        .cnt_macs(cnt_macs));

    always @(posedge clk) begin
        pm_q_a <= img[WBLK + pm_addr_a];
        pm_q_b <= img[WBLK + pm_addr_b];
        in_q   <= inbuf[in_addr];
        if (out_we) outbuf[out_addr] <= out_data;
    end

    integer b, i, errors = 0, t0, cyc_sum = 0, cls_ok = 0, cls;
    reg [15:0] expv;
    initial begin
        repeat (3) @(posedge clk); rst = 0;
        for (b = 0; b < 32; b = b + 1) begin
            for (i = 0; i < 1024; i = i + 1) inbuf[i] = 8'h00;
            if (LAYER == 1) begin
                for (i = 0; i < 512; i = i + 1) inbuf[i] = p3_all[b * 512 + i];
                for (i = 0; i < 4; i = i + 1)   inbuf[512 + i] = qrr_all[b * 4 + i];   // RR at 512..515
            end else
                for (i = 0; i < 32; i = i + 1)  inbuf[i] = fc1_all[b * 32 + i];
            for (i = 0; i < 64; i = i + 1) outbuf[i] = 16'hxxxx;
            @(negedge clk); start = 1; t0 = $time;
            @(negedge clk); start = 0;
            while (!done) @(posedge clk);
            cyc_sum = cyc_sum + ($time - t0) / 20;
            @(negedge clk);
            for (i = 0; i < COUT; i = i + 1) begin
                expv = (LAYER == 1) ? {{8{fc1_all[b*32+i][7]}}, fc1_all[b*32+i]} : lg_all[b*2+i];
                if (outbuf[i] !== expv) begin
                    if (errors < 10) $display("FAIL beat %0d out[%0d] = %0d expected %0d", b, i,
                                              $signed(outbuf[i]), $signed(expv));
                    errors = errors + 1;
                end
            end
            if (LAYER == 2) begin             // argmax (first maximum wins, as numpy)
                cls = ($signed(outbuf[1]) > $signed(outbuf[0])) ? 1 : 0;
                if (cls == cls_all[b]) cls_ok = cls_ok + 1;
                else begin $display("FAIL beat %0d class %0d expected %0d", b, cls, cls_all[b]); errors = errors + 1; end
            end
            if (cnt_macs != CIN * COUT) begin $display("FAIL: %0d MACs", cnt_macs); errors = errors + 1; end
        end
        if (LAYER == 1) $display("fc1: [p3 512 | qrr 4] = 516 -> 32 (ReLU): 32 beats x 32 outputs compared");
        else            $display("fc2: 32 -> 2 logits (int16) + argmax: 32 beats, %0d/32 classes correct", cls_ok);
        $display("   %0d MACs per beat, %0d clock cycles per beat (%5.3f cycles per MAC)", cnt_macs, cyc_sum / 32,
                 (cyc_sum / 32.0) / cnt_macs);
        if (errors == 0) $display("FC%0d: PASS", LAYER); else $display("FC%0d: FAIL (%0d errors)", LAYER, errors);
        $finish;
    end
endmodule
