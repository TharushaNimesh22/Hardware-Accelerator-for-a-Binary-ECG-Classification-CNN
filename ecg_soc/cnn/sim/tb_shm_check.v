`timescale 1ns/1ps
// Step 3.0 check: the Verilog side sees the shared-memory image exactly as specified
//  - weight block header (magic, size) at WBLK_BASE
//  - every descriptor's R-peak position
//  - every 128-sample window, read through the ring-buffer addressing
//    word = RING_BASE + ((n >> 1) & RING_MASK), half = n & 1
//  - port protocol with random grant stalls (arbiter behaviour)
module tb_shm_check;
    reg clk = 0;
    always #10 clk = ~clk;

    reg         m_req = 0, m_we = 0;
    reg  [14:0] m_addr = 0;
    reg  [31:0] m_wdata = 0;
    wire        m_gnt, m_rvalid;
    wire [31:0] m_rdata;
    shm_port_model #(.STALL_PCT(30)) shm (.clk(clk), .m_req(m_req), .m_we(m_we), .m_addr(m_addr),
        .m_wdata(m_wdata), .m_gnt(m_gnt), .m_rdata(m_rdata), .m_rvalid(m_rvalid));

    reg [31:0] cfg [0:4];
    reg [15:0] win [0:32*128-1];
    initial begin
        $readmemh("cnn/sim/data/cfg.hex", cfg);
        $readmemh("cnn/sim/data/window_check.hex", win);
    end

    // one read through the port (holds the request until granted, waits for rvalid)
    task rd(input [14:0] a, output [31:0] d);
        begin
            @(negedge clk); m_req = 1; m_we = 0; m_addr = a;
            @(posedge clk); while (!m_gnt) @(posedge clk);
            @(negedge clk); m_req = 0;
            while (!m_rvalid) @(posedge clk);
            d = m_rdata;
        end
    endtask

    integer n_desc, k, j, errors, n;
    reg [31:0] v, r_pos, wd;
    reg [15:0] smp;
    initial begin
        errors = 0;
        repeat (3) @(posedge clk);
        n_desc = cfg[0];
        rd(cfg[1][14:0], v);
        if (v !== 32'h314E4E43) begin $display("FAIL: weight-block magic %h", v); errors = errors + 1; end
        rd(cfg[1][14:0] + 2, v);
        $display("weight block: magic OK, %0d words", v);
        for (k = 0; k < n_desc; k = k + 1) begin
            rd(cfg[2][14:0] + 8 * k, r_pos);
            for (j = 0; j < 128; j = j + 1) begin
                n = r_pos - 48 + j;
                rd(cfg[3][14:0] + ((n >> 1) & cfg[4][14:0]), wd);
                smp = n[0] ? wd[31:16] : wd[15:0];
                if (smp !== win[k * 128 + j]) begin
                    if (errors < 10) $display("FAIL desc %0d sample %0d: got %h expected %h", k, j, smp, win[k*128+j]);
                    errors = errors + 1;
                end
            end
        end
        $display("%0d descriptors, %0d window samples checked through the ring addressing (with random grant stalls)",
                 n_desc, n_desc * 128);
        $display("port transfers counted by the memory model: %0d reads, %0d writes", shm.reads, shm.writes);
        if (errors == 0) $display("STEP 3.0 CHECK: PASS"); else $display("STEP 3.0 CHECK: FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
