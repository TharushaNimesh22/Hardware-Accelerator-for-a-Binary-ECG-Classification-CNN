`timescale 1ns/1ps
// Step 3.2 testbench: CNN accelerator front end on the shared-memory image
//   1. LOAD_WEIGHTS with a wrong address  -> must report a bad magic word
//   2. LOAD_WEIGHTS                       -> local copy == weight block in shared memory,
//                                            exactly <total> shared-memory reads
//   3. every descriptor: fetch + window (ring, wrap, even/odd start) + quantisation
//      -> q0 (128 values) and qrr (4 values) == notebook; reads == 5 + 64/65 per beat
// The shared memory randomly withholds the grant (STALL_PCT) like a busy arbiter.
module tb_frontend;
    parameter STALL_PCT = 30;
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    wire        m_req, m_we, m_gnt, m_rvalid;
    wire [14:0] m_addr;
    wire [31:0] m_wdata, m_rdata;
    shm_port_model #(.STALL_PCT(STALL_PCT)) shm (.clk(clk), .m_req(m_req), .m_we(m_we), .m_addr(m_addr),
        .m_wdata(m_wdata), .m_gnt(m_gnt), .m_rdata(m_rdata), .m_rvalid(m_rvalid));

    reg         cmd_load = 0, cmd_beat = 0;
    reg  [14:0] wblk_addr = 0, desc_addr = 0, ring_base = 0, ring_mask = 0;
    wire        busy, done, weights_valid, err_magic;
    wire        q0_we, qrr_we;
    wire [6:0]  q0_addr;
    wire [1:0]  qrr_idx;
    wire [7:0]  q0_data, qrr_data;
    reg  [12:0] pm_addr_a = 0, pm_addr_b = 0;
    wire [31:0] pm_q_a, pm_q_b, cnt_reads, cnt_stalls;
    cnn_frontend dut (.clk(clk), .rst(rst), .cmd_load(cmd_load), .cmd_beat(cmd_beat),
        .wblk_addr(wblk_addr), .desc_addr(desc_addr), .ring_base(ring_base), .ring_mask(ring_mask),
        .busy(busy), .done(done), .weights_valid(weights_valid), .err_magic(err_magic),
        .m_req(m_req), .m_we(m_we), .m_addr(m_addr), .m_wdata(m_wdata), .m_gnt(m_gnt),
        .m_rdata(m_rdata), .m_rvalid(m_rvalid),
        .q0_we(q0_we), .q0_addr(q0_addr), .q0_data(q0_data), .qrr_we(qrr_we), .qrr_idx(qrr_idx),
        .qrr_data(qrr_data), .pm_addr_a(pm_addr_a), .pm_q_a(pm_q_a), .pm_addr_b(pm_addr_b), .pm_q_b(pm_q_b),
        .cnt_reads(cnt_reads), .cnt_stalls(cnt_stalls));

    reg [31:0] cfg [0:4];
    reg [7:0]  q0_exp [0:32*128-1];
    reg [7:0]  qrr_exp [0:32*4-1];
    reg [31:0] img [0:32767];
    reg [7:0]  q0_got [0:127];
    reg [7:0]  qrr_got [0:3];
    initial begin
        $readmemh("cnn/sim/data/cfg.hex", cfg);
        $readmemh("cnn/sim/data/q0_expected.hex", q0_exp);
        $readmemh("cnn/sim/data/qrr_expected.hex", qrr_exp);
        $readmemh("cnn/sim/data/shm.hex", img);
    end
    always @(posedge clk) begin
        if (q0_we)  q0_got[q0_addr]   <= q0_data;
        if (qrr_we) qrr_got[qrr_idx]  <= qrr_data;
    end

    task run_cmd(input is_load);
        begin
            @(negedge clk); if (is_load) cmd_load = 1; else cmd_beat = 1;
            @(negedge clk); cmd_load = 0; cmd_beat = 0;
            while (!done) @(posedge clk);
            @(negedge clk);
        end
    endtask

    integer errors = 0, k, i, total, n_desc, t0, cyc, cyc_sum = 0, rd_sum = 0, st_sum = 0, words;
    integer r64 = 0, r65 = 0;
    initial begin
        repeat (4) @(posedge clk); rst = 0;
        n_desc = cfg[0]; ring_base = cfg[3]; ring_mask = cfg[4];

        // ---- 1. bad weight-block address
        wblk_addr = cfg[2];                      // points at the descriptors, not the weights
        run_cmd(1);
        if (!err_magic || weights_valid) begin $display("FAIL: bad magic not detected"); errors = errors + 1; end
        else $display("1) wrong weight-block address: magic error detected (weights_valid = 0)  OK");

        // ---- 2. LOAD_WEIGHTS
        wblk_addr = cfg[1];
        t0 = $time; run_cmd(1); cyc = ($time - t0) / 20;
        total = img[cfg[1] + 2];
        if (err_magic || !weights_valid) begin $display("FAIL: weights not loaded"); errors = errors + 1; end
        if (cnt_reads != total) begin $display("FAIL: load used %0d reads, expected %0d", cnt_reads, total); errors = errors + 1; end
        for (i = 0; i < total; i = i + 1) begin
            @(negedge clk) pm_addr_a = i; @(negedge clk);
            if (pm_q_a !== img[cfg[1] + i]) begin
                if (errors < 10) $display("FAIL: local weight word %0d = %h, shared memory %h", i, pm_q_a, img[cfg[1]+i]);
                errors = errors + 1;
            end
        end
        $display("2) LOAD_WEIGHTS: %0d words copied once, %0d shared-memory reads, %0d stall cycles, %0d clock cycles",
                 total, cnt_reads, cnt_stalls, cyc);

        // ---- 3. beats
        for (k = 0; k < n_desc; k = k + 1) begin
            desc_addr = cfg[2] + 8 * k;
            for (i = 0; i < 128; i = i + 1) q0_got[i] = 8'hxx;
            t0 = $time; run_cmd(0); cyc = ($time - t0) / 20;
            for (i = 0; i < 128; i = i + 1)
                if (q0_got[i] !== q0_exp[k * 128 + i]) begin
                    if (errors < 10) $display("FAIL beat %0d q0[%0d] = %0d expected %0d", k, i,
                                              $signed(q0_got[i]), $signed(q0_exp[k*128+i]));
                    errors = errors + 1;
                end
            for (i = 0; i < 4; i = i + 1)
                if (qrr_got[i] !== qrr_exp[k * 4 + i]) begin
                    if (errors < 10) $display("FAIL beat %0d qrr[%0d] = %0d expected %0d", k, i,
                                              $signed(qrr_got[i]), $signed(qrr_exp[k*4+i]));
                    errors = errors + 1;
                end
            words = cnt_reads - 5;
            if (words == 64) r64 = r64 + 1; else if (words == 65) r65 = r65 + 1;
            else begin $display("FAIL beat %0d: %0d window reads", k, words); errors = errors + 1; end
            cyc_sum = cyc_sum + cyc; rd_sum = rd_sum + cnt_reads; st_sum = st_sum + cnt_stalls;
        end
        $display("3) %0d beats: q0 (128) and qrr (4) checked; window reads: %0d beats x 64 words, %0d beats x 65 words",
                 n_desc, r64, r65);
        $display("   per beat: %0d.%0d shared-memory reads, %0d stall cycles (avg), %0d clock cycles (avg, front end)",
                 rd_sum / n_desc, (rd_sum * 10 / n_desc) % 10, st_sum / n_desc, cyc_sum / n_desc);
        if (errors == 0) $display("STEP 3.2 FRONT END: PASS"); else $display("STEP 3.2 FRONT END: FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
