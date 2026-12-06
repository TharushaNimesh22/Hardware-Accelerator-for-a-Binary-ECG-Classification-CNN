`timescale 1ns/1ps
// Step 3.1 testbench: MAC unit and requantisation unit
//   A) MAC: 2,000 random sequences (1..600 products) vs a 64-bit reference
//   B) requant: 50,000 random cases (full int32 acc, all modes, sh 1..47), pipelined, vs reference
//   C) the real model: MAC -> requant chain on 4,864 cases from the network
//      (input & RR quantisation, conv1, fc1, fc2 logits) from unit_vectors.hex
module tb_units;
    reg clk = 0;
    always #10 clk = ~clk;

    // ---------------- DUTs
    reg               clear = 0, en = 0;
    reg  signed [31:0] bias = 0;
    reg  signed [7:0]  a = 0, b = 0;
    wire signed [31:0] acc;
    mac_unit u_mac (.clk(clk), .clear(clear), .en(en), .bias(bias), .a(a), .b(b), .acc(acc));

    reg                rq_v = 0;
    reg  signed [31:0] rq_acc = 0;
    reg         [15:0] rq_m = 0;
    reg         [5:0]  rq_sh = 1;
    reg         [1:0]  rq_mode = 0;
    wire               rq_ov;
    wire signed [15:0] rq_y;
    requant u_rq (.clk(clk), .in_valid(rq_v), .acc(rq_acc), .m(rq_m), .sh(rq_sh), .mode(rq_mode),
                  .out_valid(rq_ov), .y(rq_y));

    // ---------------- reference requantisation (64-bit)
    function signed [31:0] ref_rq(input signed [31:0] x, input [15:0] m, input [5:0] s, input [1:0] md);
        reg signed [63:0] t;
        begin
            t = ($signed({{32{x[31]}}, x}) * $signed({48'd0, m}) + (64'sd1 <<< (s - 1))) >>> s;
            if (md == 0)      ref_rq = (t < 0) ? 0 : (t > 127) ? 127 : t;
            else if (md == 1) ref_rq = (t < -128) ? -128 : (t > 127) ? 127 : t;
            else              ref_rq = (t < -32768) ? -32768 : (t > 32767) ? 32767 : t;
        end
    endfunction

    integer seed = 7, i, j, n, errA = 0, errB = 0, errC = 0, cases = 0, maxlen = 0;
    reg signed [63:0] ref;

    // ---------------- B: pipelined random requant with an expected-value queue
    reg signed [31:0] qexp [0:3];

    // ---------------- C: file-driven cases
    reg [31:0] uv [0:200000];
    integer p, np, md, shv;
    reg signed [31:0] expv;

    initial begin
        $readmemh("cnn/sim/data/unit_vectors.hex", uv);
        repeat (2) @(posedge clk);

        // ======== A: MAC random
        for (i = 0; i < 2000; i = i + 1) begin
            n = 1 + ($random(seed) & 32'h7fffffff) % 600;
            @(negedge clk);
            bias = $random(seed) >>> 6;  ref = bias;
            for (j = 0; j < n; j = j + 1) begin
                clear = (j == 0); en = 1; a = $random(seed); b = $random(seed);
                ref = ref + a * b;
                @(negedge clk);
            end
            clear = 0; en = 0;
            if (acc !== ref[31:0]) begin
                if (errA < 5) $display("A FAIL seq %0d: acc %0d ref %0d", i, acc, ref);
                errA = errA + 1;
            end
        end
        $display("A) MAC unit, 2000 random sequences (1..600 products): %0d errors", errA);

        // ======== B: requant random, one new input per clock (pipelined)
        for (i = 0; i < 50000 + 2; i = i + 1) begin
            @(negedge clk);
            if (i >= 2) begin                     // output of the input applied 2 cycles ago
                if (rq_y !== qexp[(i - 2) % 4][15:0] || !rq_ov) begin
                    if (errB < 5) $display("B FAIL %0d: y %0d exp %0d", i - 2, rq_y, qexp[(i-2)%4]);
                    errB = errB + 1;
                end
            end
            if (i < 50000) begin
                rq_v = 1; rq_acc = $random(seed); rq_m = 16384 + (($random(seed) & 32'h7fffffff) % 16384);
                rq_sh = 1 + (($random(seed) & 32'h7fffffff) % 47); rq_mode = ($random(seed) & 32'h7fffffff) % 3;
                if (i % 3 == 0) rq_acc = rq_acc >>> (($random(seed) & 32'h7fffffff) % 31);  // also small values
                qexp[i % 4] = ref_rq(rq_acc, rq_m, rq_sh, rq_mode);
            end else rq_v = 0;
        end
        $display("B) requant unit, 50000 random cases (pipelined, 1 per clock): %0d errors", errB);

        // ======== C: real-model cases through MAC -> requant
        p = 0;
        while (uv[p] !== 32'hffffffff) begin
            np = uv[p][15:0]; md = uv[p][17:16]; shv = uv[p][29:24];
            if (np > maxlen) maxlen = np;
            @(negedge clk);
            bias = uv[p + 1];
            if (np == 0) begin clear = 1; en = 0; @(negedge clk); end
            for (j = 0; j < np; j = j + 1) begin
                clear = (j == 0); en = 1; a = uv[p + 4 + j][7:0]; b = uv[p + 4 + j][15:8];
                @(negedge clk);
            end
            clear = 0; en = 0;
            rq_v = 1; rq_acc = acc; rq_m = uv[p + 2][15:0]; rq_sh = shv; rq_mode = md;
            @(negedge clk); rq_v = 0;
            @(negedge clk);
            expv = uv[p + 3];
            if (rq_y !== expv[15:0]) begin
                if (errC < 5) $display("C FAIL case %0d (mode %0d, %0d products): y %0d expected %0d",
                                       cases, md, np, rq_y, expv);
                errC = errC + 1;
            end
            cases = cases + 1;
            p = p + 4 + np;
        end
        $display("C) real model, MAC -> requant: %0d cases (up to %0d products each): %0d errors",
                 cases, maxlen, errC);

        if (errA + errB + errC == 0) $display("STEP 3.1 UNITS: PASS");
        else                         $display("STEP 3.1 UNITS: FAIL");
        $finish;
    end
endmodule
