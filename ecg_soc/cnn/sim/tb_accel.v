`timescale 1ns/1ps
// Step 3.6 / 4.3 testbench: complete CNN accelerator (parameter P = MAC lanes) on the shared-memory image, driven like the CPU will:
//   0. RUN_BATCH before LOAD_WEIGHTS  -> must report an error
//   1. LOAD_WEIGHTS (once)            -> 5,154 shared-memory reads
//   2. RUN_BATCH of 32 descriptors    -> results written into the descriptors in shared memory
//   3. the WHOLE shared memory is compared with the golden model (expected_shm.hex),
//      except descriptor word 6 (the hardware's own cycle count, which the model leaves 0)
//   4. counters: reads, writes, MACs, cycles per beat
module tb_accel;
    parameter STALL_PCT = 0;
    parameter P = 1;
    localparam integer SW_CYCLES = 10891005;      // software baseline, PicoRV32 with DSP multiplier
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    wire        m_req, m_we, m_gnt, m_rvalid;
    wire [14:0] m_addr;
    wire [31:0] m_wdata, m_rdata;
    shm_port_model #(.STALL_PCT(STALL_PCT)) shm (.clk(clk), .m_req(m_req), .m_we(m_we), .m_addr(m_addr),
        .m_wdata(m_wdata), .m_gnt(m_gnt), .m_rdata(m_rdata), .m_rvalid(m_rvalid));

    reg         s_sel = 0, s_we = 0;
    reg  [5:0]  s_addr = 0;
    reg  [31:0] s_wdata = 0;
    wire [31:0] s_rdata;
    wire        irq_done;
    cnn_accel #(.P(P)) dut (.clk(clk), .rst(rst), .s_sel(s_sel), .s_we(s_we), .s_addr(s_addr), .s_wdata(s_wdata),
        .s_rdata(s_rdata), .irq_done(irq_done), .m_req(m_req), .m_we(m_we), .m_addr(m_addr),
        .m_wdata(m_wdata), .m_gnt(m_gnt), .m_rdata(m_rdata), .m_rvalid(m_rvalid));

    // CPU bus helpers
    task wr(input [5:0] a, input [31:0] v);
        begin @(negedge clk); s_sel = 1; s_we = 1; s_addr = a; s_wdata = v; @(negedge clk); s_sel = 0; s_we = 0; end
    endtask
    task rd(input [5:0] a, output [31:0] v);
        begin @(negedge clk); s_sel = 1; s_we = 0; s_addr = a; @(negedge clk); v = s_rdata; s_sel = 0; end
    endtask
    task wait_done;
        reg [31:0] st;
        begin st = 1; while (st[0]) rd(6'h04, st); end
    endtask

    reg [31:0] cfg [0:4];
    reg [31:0] exp_mem [0:32767];
    initial begin
        $readmemh("cnn/sim/data/cfg.hex", cfg);
        $readmemh("cnn/sim/data/expected_shm.hex", exp_mem);
    end

    integer errors = 0, i, n, dw, sumcyc = 0, cmin = 1 << 30, cmax = 0;
    reg [31:0] st, cyc, rds, wrs, macs, stl, v;
    initial begin
        repeat (4) @(posedge clk); rst = 0;
        n = cfg[0];
        wr(6'h08, cfg[1]); wr(6'h0C, cfg[2]); wr(6'h10, n); wr(6'h14, cfg[3]); wr(6'h18, cfg[4]);

        //  0. RUN_BATCH without weights
        wr(6'h00, 32'h2); wait_done; rd(6'h04, st);
        if (!st[3]) begin $display("FAIL: RUN_BATCH without weights not rejected"); errors = errors + 1; end
        else $display("0) RUN_BATCH before LOAD_WEIGHTS: rejected with error flag  OK");

        //  1. LOAD_WEIGHTS
        wr(6'h00, 32'h1); wait_done; rd(6'h04, st);
        rd(6'h20, cyc); rd(6'h24, rds); rd(6'h28, wrs);
        if (!st[2] || st[3]) begin $display("FAIL: weights not valid"); errors = errors + 1; end
        if (rds != 5154 || wrs != 0) begin $display("FAIL: load reads %0d writes %0d", rds, wrs); errors = errors + 1; end
        $display("1) LOAD_WEIGHTS: %0d shared-memory reads, %0d writes, %0d cycles (once)", rds, wrs, cyc);

        //  2. RUN_BATCH
        wr(6'h00, 32'h2); wait_done; rd(6'h04, st);
        rd(6'h20, cyc); rd(6'h24, rds); rd(6'h28, wrs); rd(6'h2C, macs); rd(6'h30, stl);
        if (st[3]) begin $display("FAIL: error flag after batch"); errors = errors + 1; end

        //  3. compare the whole shared memory
        for (i = 0; i < 32768; i = i + 1) begin
            dw = i - cfg[2];
            if (dw >= 0 && dw < 8 * n && (dw % 8) == 6) begin           // per-beat cycle count
                v = shm.mem[i];
                sumcyc = sumcyc + v; if (v < cmin) cmin = v; if (v > cmax) cmax = v;
            end else if (shm.mem[i] !== exp_mem[i]) begin
                if (errors < 10) $display("FAIL: shared memory word 0x%04h = %h, expected %h (descriptor %0d word %0d)",
                                          i, shm.mem[i], exp_mem[i], dw / 8, dw % 8);
                errors = errors + 1;
            end
        end
        $display("2) RUN_BATCH of %0d beats: shared memory == golden model (logits, DONE+class in every descriptor)", n);

        //  4. counters
        if (rds != 2224 || wrs != 3 * n) begin $display("FAIL: batch reads %0d writes %0d", rds, wrs); errors = errors + 1; end
        if (macs != 146624 * n) begin $display("FAIL: MACs %0d", macs); errors = errors + 1; end
        $display("3) transfers: %0d reads + %0d writes = %0d.%0d reads + %0d writes per beat (golden: 69.5 + 3)",
                 rds, wrs, rds / n, (rds * 10 / n) % 10, wrs / n);
        $display("   MACs: %0d per beat;  grant stalls: %0d", macs / n, stl);
        $display("4) cycles: batch %0d = %0d per beat end-to-end; per-beat counter in descriptors: avg %0d, min %0d, max %0d",
                 cyc, cyc / n, sumcyc / n, cmin, cmax);
        $display("   P=%0d: %0d cycles/beat, %5.2f MACs per clock", P, sumcyc / n, macs * 1.0 / cyc);
        $display("   %5.3f cycles per MAC;  speed-up vs software (%0d cycles/beat): %5.1f x",
                 cyc * 1.0 / macs, SW_CYCLES, SW_CYCLES * 1.0 * n / cyc);
        if (errors == 0) $display("ACCELERATOR P=%0d stall=%0d%%: PASS", P, STALL_PCT); else $display("ACCELERATOR P=%0d stall=%0d%%: FAIL (%0d errors)", P, STALL_PCT, errors);
        $finish;
    end
endmodule
