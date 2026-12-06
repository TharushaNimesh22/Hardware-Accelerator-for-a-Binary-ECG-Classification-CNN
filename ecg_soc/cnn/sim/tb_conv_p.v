`timescale 1ns/1ps
// Step 4.2 testbench: convolution engine with P MAC lanes (Conv1d + ReLU + MaxPool2)
//   LAYER = 1 : conv1  q0 [1x128]  -> p1 [8x64]
//   LAYER = 2 : conv2  p1 [8x64]   -> p2 [16x32]
//   LAYER = 3 : conv3  p2 [16x32]  -> p3 [32x16]
// For each of the 32 test beats: load the layer input (from the notebook's expected values),
// run the engine with the weights in the P lanes (wlane_P<P>.hex = what cnn_wmem holds after
// LOAD_WEIGHTS, verified in step 4.1) and the param RAM (wparam.hex), compare every output value.
module tb_conv_p;
    parameter LAYER = 1;
    parameter P = 1;
    `include "cnn_layout.vh"
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    // layer table: cin, cout, k, len, pad, parameter offset, weight offset (words in the weight block)
    // (integer localparams: 32-bit, so products such as CIN*LEN = 512 cannot overflow)
    localparam integer CIN  = (LAYER == 1) ? 1   : (LAYER == 2) ? 8   : 16;
    localparam integer COUT = (LAYER == 1) ? 8   : (LAYER == 2) ? 16  : 32;
    localparam integer K    = (LAYER == 1) ? 7   : 5;
    localparam integer LEN  = (LAYER == 1) ? 128 : (LAYER == 2) ? 64  : 32;
    localparam integer PAD  = (LAYER == 1) ? 3   : 2;
    localparam integer PBASE = (LAYER == 1) ? PB1 : (LAYER == 2) ? PB2 : PB3;
    localparam integer LBASE = (LAYER == 1) ? LB1 : (LAYER == 2) ? LB2 : LB3;
    localparam integer N_IN  = CIN * LEN;
    localparam integer N_OUT = COUT * LEN / 2;

    reg [8*P-1:0] lanes [0:LANE_DEPTH-1];
    reg [31:0]    prm   [0:255];
    reg [7:0]  in_all  [0:32*512-1];
    reg [7:0]  exp_all [0:32*512-1];
    reg [7:0]  inbuf  [0:511];
    reg [7:0]  outbuf [0:511];
    initial begin
        case (P)
            1:  $readmemh("cnn/sim/data/wlane_P1.hex",  lanes);
            2:  $readmemh("cnn/sim/data/wlane_P2.hex",  lanes);
            4:  $readmemh("cnn/sim/data/wlane_P4.hex",  lanes);
            8:  $readmemh("cnn/sim/data/wlane_P8.hex",  lanes);
            16: $readmemh("cnn/sim/data/wlane_P16.hex", lanes);
        endcase
        $readmemh("cnn/sim/data/wparam.hex", prm);
        if (LAYER == 1) $readmemh("cnn/sim/data/q0_expected.hex", in_all);
        if (LAYER == 2) $readmemh("cnn/sim/data/p1_expected.hex", in_all);
        if (LAYER == 3) $readmemh("cnn/sim/data/p2_expected.hex", in_all);
        if (LAYER == 1) $readmemh("cnn/sim/data/p1_expected.hex", exp_all);
        if (LAYER == 2) $readmemh("cnn/sim/data/p2_expected.hex", exp_all);
        if (LAYER == 3) $readmemh("cnn/sim/data/p3_expected.hex", exp_all);
    end

    reg         start = 0;
    wire        busy, done, out_we;
    wire [14:0] w_addr;
    reg  [8*P-1:0] w_q;
    wire [7:0]  p_addr;
    reg  [31:0] p_q;
    wire [9:0]  in_addr, out_addr;
    reg  [7:0]  in_q;
    wire [7:0]  out_data;
    wire [31:0] cnt_macs, cnt_stalls;
    cnn_conv_p #(.P(P)) dut (.clk(clk), .rst(rst), .start(start), .cin(CIN[5:0]), .cout(COUT[5:0]), .k(K[3:0]),
        .len(LEN[7:0]), .pad(PAD[2:0]), .pbase(PBASE[7:0]), .lbase(LBASE[14:0]), .busy(busy), .done(done),
        .w_addr(w_addr), .w_q(w_q), .p_addr(p_addr), .p_q(p_q),
        .in_addr(in_addr), .in_q(in_q), .out_we(out_we), .out_addr(out_addr), .out_data(out_data),
        .cnt_macs(cnt_macs), .cnt_stalls(cnt_stalls));

    // local memories with 1-clock read latency (as the M9K blocks)
    always @(posedge clk) begin
        w_q    <= lanes[w_addr];
        p_q    <= prm[p_addr];
        in_q   <= inbuf[in_addr];
        if (out_we) outbuf[out_addr] <= out_data;
    end

    integer b, i, errors = 0, t0, cyc, cyc_sum = 0;
    initial begin
        repeat (3) @(posedge clk); rst = 0;
        for (b = 0; b < 32; b = b + 1) begin
            for (i = 0; i < 512; i = i + 1) begin inbuf[i] = (i < N_IN) ? in_all[b * N_IN + i] : 8'h00; outbuf[i] = 8'hxx; end
            @(negedge clk); start = 1; t0 = $time;
            @(negedge clk); start = 0;
            while (!done) @(posedge clk);
            cyc = ($time - t0) / 20;  cyc_sum = cyc_sum + cyc;
            @(negedge clk);
            for (i = 0; i < N_OUT; i = i + 1)
                if (outbuf[i] !== exp_all[b * N_OUT + i]) begin
                    if (errors < 10) $display("FAIL beat %0d out[%0d] (ch %0d, pos %0d) = %0d expected %0d", b, i,
                                              i / (LEN / 2), i % (LEN / 2), $signed(outbuf[i]), $signed(exp_all[b*N_OUT+i]));
                    errors = errors + 1;
                end
            if (cnt_macs != COUT * LEN * CIN * K) begin $display("FAIL: %0d MACs", cnt_macs); errors = errors + 1; end
        end
        $display("P=%0d conv%0d: %0dx%0d -> %0dx%0d (k=%0d): 32 beats x %0d outputs, %0d MACs, %0d cycles/beat (%5.3f MAC/clk), %0d stall clk -> %0s",
                 P, LAYER, CIN, LEN, COUT, LEN / 2, K, N_OUT, cnt_macs, cyc_sum / 32, cnt_macs / (cyc_sum / 32.0),
                 cnt_stalls, errors ? "FAIL" : "PASS");
        if (errors) $display("   %0d errors", errors);
        $finish;
    end
endmodule
