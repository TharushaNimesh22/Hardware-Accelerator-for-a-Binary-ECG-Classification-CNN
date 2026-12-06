`timescale 1ns/1ps
// ============================================================================
// Step 4.1 test: weight lanes + re-ordering loader (cnn_wmem), for one value of P.
//   1. pushes the weight block (wblk.hex) like the front end does: at most 4 words
//      issued-and-not-consumed, 1-clock memory latency, grant withheld STALL_PCT % of the time
//   2. reads every lane address through the engine read port -> compares with wlane_P<P>.hex
//   3. reads the param RAM -> compares with wparam.hex
// Run from the ecg_soc folder:  vsim -c -do cnn/sim/run_wmem.do   (all P)
// ============================================================================
module tb_wmem;
    parameter P = 1;
    parameter STALL_PCT = 30;
    `include "cnn_layout.vh"

    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    reg         ld_start = 0, ld_push = 0;
    reg  [31:0] ld_word;
    wire        ld_pop, ld_busy;
    wire [15:0] ld_words;
    reg  [14:0] w_addr = 0;
    wire [8*P-1:0] w_q;
    reg  [7:0]  p_addr = 0;
    wire [31:0] p_q;
    cnn_wmem #(.P(P)) dut (.clk(clk), .rst(rst), .ld_start(ld_start), .ld_push(ld_push), .ld_word(ld_word),
        .ld_pop(ld_pop), .ld_busy(ld_busy), .ld_words(ld_words),
        .w_addr(w_addr), .w_q(w_q), .p_addr(p_addr), .p_q(p_q));

    reg [31:0]    wblk  [0:WB_WORDS-1];
    reg [8*P-1:0] lexp  [0:LANE_DEPTH-1];
    reg [31:0]    pexp  [0:PWORDS-1];

    //  "front end": issue reads with credits, data one clock later
    integer seed = 11, issued = 0, popped = 0, cyc = 0, t0;
    reg     rd_q = 0, issuing = 0; reg [15:0] rd_idx;
    always @(posedge clk) begin
        if (ld_pop) popped <= popped + 1;
        ld_push <= rd_q; ld_word <= wblk[rd_idx];          // data of last clock's read
        rd_q <= 0;
        if (!rst && issuing && issued < WB_WORDS && (issued - popped - ld_pop) < 4 &&
            ((($random(seed) & 32'h7fffffff) % 100) >= STALL_PCT)) begin
            rd_q <= 1; rd_idx <= issued; issued <= issued + 1;
        end
        cyc <= cyc + 1;
    end

    integer a, j, errs = 0, perr = 0, load_cyc;
    initial begin
        $readmemh("cnn/sim/data/wblk.hex", wblk);
        $readmemh("cnn/sim/data/wparam.hex", pexp);
        case (P)
            1:  $readmemh("cnn/sim/data/wlane_P1.hex",  lexp);
            2:  $readmemh("cnn/sim/data/wlane_P2.hex",  lexp);
            4:  $readmemh("cnn/sim/data/wlane_P4.hex",  lexp);
            8:  $readmemh("cnn/sim/data/wlane_P8.hex",  lexp);
            16: $readmemh("cnn/sim/data/wlane_P16.hex", lexp);
        endcase
        repeat (3) @(posedge clk); rst = 0;
        @(negedge clk) ld_start = 1; @(negedge clk) ld_start = 0;
        t0 = cyc; issuing = 1;
        wait (ld_words == WB_WORDS);
        @(posedge clk); while (ld_busy) @(posedge clk);
        load_cyc = cyc - t0;
        issuing = 0;
        // read back the lanes
        for (a = 0; a < LANE_DEPTH; a = a + 1) begin
            @(negedge clk) w_addr = a;
            @(negedge clk);
            if (w_q !== lexp[a]) begin
                if (errs < 5) $display("  lane addr %0d: got %h expected %h", a, w_q, lexp[a]);
                errs = errs + 1;
            end
        end
        //  read back the params
        for (a = 0; a < PWORDS; a = a + 1) begin
            @(negedge clk) p_addr = a;
            @(negedge clk);
            if (p_q !== pexp[a]) begin
                if (perr < 5) $display("  param %0d: got %h expected %h", a, p_q, pexp[a]);
                perr = perr + 1;
            end
        end
        $display("P=%0d stall=%0d%%: lane depth %0d (bases %0d %0d %0d %0d %0d), load %0d cycles, %0d words -> lanes %0s (%0d errors), params %0s",
                 P, STALL_PCT, LANE_DEPTH, LB1, LB2, LB3, LB4, LB5, load_cyc, ld_words,
                 errs ? "FAIL" : "PASS", errs, perr ? "FAIL" : "PASS");
        $finish;
    end
endmodule
