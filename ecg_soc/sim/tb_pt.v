`timescale 1ns/1ps
// ============================================================================
// Step 5.2 stand-alone test of the Pan-Tompkins accelerator as a SHARED-MEMORY MASTER.
//   Memory: mem/shm.hex (made by tools/make_mem_image.py), modelled as port B of the
//   shared memory with a grant that can be withheld randomly (stall %).
//   Runs:   1) SRC = 0, LEN = N,     no stalls
//           2) SRC = 0, LEN = N,     grant withheld 30 % of the cycles  (gap tolerance)
//           3) SRC = 1, LEN = N - 1, grant withheld 30 %                (odd start sample)
//           4) SRC = 0, LEN = N,     grant withheld 75 % -> samples arrive with gaps
//   Each run checks the R-peak list written to shared memory (word 0x4800) against the
//   golden model (mem/pt_expected_src0.txt / src1.txt) and checks the transfer counts.
// Run from the ecg_soc folder.
// ============================================================================
module tb_pt;
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    // ---------------- shared memory, port B model
    reg  [31:0] mem [0:32767];
    integer     stall_pct = 0, seed = 7;
    reg         stall = 0;
    wire        m_req, m_we; wire [14:0] m_addr; wire [31:0] m_wdata;
    reg  [31:0] m_rdata; reg m_rvalid = 0;
    wire        m_gnt = !stall;
    always @(posedge clk) begin
        stall    <= (stall_pct > 0) && ((($random(seed) & 32'h7fffffff) % 100) < stall_pct);
        m_rvalid <= 0;
        if (m_req && m_gnt) begin
            if (m_we) mem[m_addr] <= m_wdata;
            else begin m_rdata <= mem[m_addr]; m_rvalid <= 1; end
        end
    end

    // ---------------- DUT
    reg sel = 0, we = 0; reg [12:0] addr = 0; reg [31:0] wdata = 0; wire [31:0] rdata;
    pan_tompkins_accel dut(.clk(clk), .rst(rst), .sel(sel), .we(we), .addr(addr), .wdata(wdata), .rdata(rdata),
        .m_req(m_req), .m_we(m_we), .m_addr(m_addr), .m_wdata(m_wdata),
        .m_gnt(m_gnt), .m_rdata(m_rdata), .m_rvalid(m_rvalid), .irq_done());

    task wr(input [12:0] a, input [31:0] d); begin
        @(negedge clk); sel = 1; we = 1; addr = a; wdata = d; @(negedge clk); sel = 0; we = 0; end endtask
    task rd(input [12:0] a, output [31:0] d); begin
        @(negedge clk); sel = 1; we = 0; addr = a; @(negedge clk); sel = 0; d = rdata; end endtask

    integer N, fails = 0;
    task run(input integer src, input integer len, input integer pct, input [8*24-1:0] expf);
        integer f, ne, e, i, bad, r;
        reg [31:0] st, np, cyc, nrd, nwr, nst, exp_rd;
        begin
            for (i = 0; i < 512; i = i + 1) mem[15'h4800 + i] = 32'hDEADBEEF;   // poison the peak list
            stall_pct = pct;
            wr(13'h08, src); wr(13'h0C, len);
            wr(13'h20, 32'h4800); wr(13'h24, 32'h6000); wr(13'h28, 32'h1FFF);
            wr(13'h00, 1);
            st = 1; while (st[0]) rd(13'h04, st);
            stall_pct = 0;
            rd(13'h10, np); rd(13'h14, cyc); rd(13'h2C, nrd); rd(13'h30, nwr); rd(13'h34, nst);
            exp_rd = ((src + len - 1) >> 1) - (src >> 1) + 1;
            f = $fopen(expf, "r");
            if (f == 0) begin $display("cannot open %0s - run tools/make_mem_image.py first", expf); $finish; end
            r = $fscanf(f, "%d", ne);
            bad = (np != ne) || (nrd != exp_rd) || (nwr != np) || st[3] || st[2];
            for (i = 0; i < ne; i = i + 1) begin
                r = $fscanf(f, "%d", e);
                if (i < np && mem[15'h4800 + i] != e) begin
                    if (bad < 4) $display("   peak %0d: hw %0d  expected %0d", i, mem[15'h4800 + i], e);
                    bad = bad + 1;
                end
            end
            $fclose(f);
            if (mem[15'h4800 + np] != 32'hDEADBEEF) bad = bad + 1;          // nothing written past the list
            $display("SRC=%0d LEN=%0d stall=%0d%%: peaks %0d (exp %0d)  cycles %0d  reads %0d (exp %0d)  writes %0d  stalls %0d  -> %0s",
                     src, len, pct, np, ne, cyc, nrd, exp_rd, nwr, nst, bad ? "FAIL" : "PASS");
            fails = fails + (bad != 0);
        end
    endtask

    initial begin
        $readmemh("mem/shm.hex", mem);
        N = mem[15'h4A00];                                   // record header: N samples
        repeat (4) @(posedge clk); rst = 0;
        run(0, N,     0,  "mem/pt_expected_src0.txt");
        run(0, N,     30, "mem/pt_expected_src0.txt");
        run(1, N - 1, 30, "mem/pt_expected_src1.txt");
        run(0, N,     75, "mem/pt_expected_src0.txt");   // memory slower than the pipeline: gaps
        $display("tb_pt: %0s", fails ? "FAIL" : "ALL PASS");
        $finish;
    end
endmodule
