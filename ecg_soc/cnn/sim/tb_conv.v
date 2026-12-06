`timescale 1ns/1ps
// Step 3.3 / 3.4 testbench: convolution engine (Conv1d + ReLU + MaxPool2), 1 MAC per clock
//   LAYER = 1 : conv1  q0 [1x128]  -> p1 [8x64]
//   LAYER = 2 : conv2  p1 [8x64]   -> p2 [16x32]
//   LAYER = 3 : conv3  p2 [16x32]  -> p3 [32x16]
// For each of the 32 test beats: load the layer input (from the notebook's expected values),
// run the engine with the weights of the local parameter memory, compare every output value.
module tb_conv;
    parameter LAYER = 1;
    localparam WBLK = 32'h3000;
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;

    // layer table: cin, cout, k, len, pad, parameter offset, weight offset (words in the weight block)
    // (integer localparams: 32-bit, so products such as CIN*LEN = 512 cannot overflow)
    localparam integer CIN  = (LAYER == 1) ? 1   : (LAYER == 2) ? 8   : 16;
    localparam integer COUT = (LAYER == 1) ? 8   : (LAYER == 2) ? 16  : 32;
    localparam integer K    = (LAYER == 1) ? 7   : 5;
    localparam integer LEN  = (LAYER == 1) ? 128 : (LAYER == 2) ? 64  : 32;
    localparam integer PAD  = (LAYER == 1) ? 3   : 2;
    localparam integer POFS = (LAYER == 1) ? 16  : (LAYER == 2) ? 46  : 238;
    localparam integer WOFS = (LAYER == 1) ? 32  : (LAYER == 2) ? 78  : 302;
    localparam integer N_IN  = CIN * LEN;
    localparam integer N_OUT = COUT * LEN / 2;

    reg [31:0] img [0:32767];
    reg [7:0]  in_all  [0:32*512-1];
    reg [7:0]  exp_all [0:32*512-1];
    reg [7:0]  inbuf  [0:511];
    reg [7:0]  outbuf [0:511];
    initial begin
        $readmemh("cnn/sim/data/shm.hex", img);
        if (LAYER == 1) $readmemh("cnn/sim/data/q0_expected.hex", in_all);
        if (LAYER == 2) $readmemh("cnn/sim/data/p1_expected.hex", in_all);
        if (LAYER == 3) $readmemh("cnn/sim/data/p2_expected.hex", in_all);
        if (LAYER == 1) $readmemh("cnn/sim/data/p1_expected.hex", exp_all);
        if (LAYER == 2) $readmemh("cnn/sim/data/p2_expected.hex", exp_all);
        if (LAYER == 3) $readmemh("cnn/sim/data/p3_expected.hex", exp_all);
    end

    reg         start = 0;
    wire        busy, done, out_we;
    wire [12:0] pm_addr_a, pm_addr_b;
    reg  [31:0] pm_q_a, pm_q_b;
    wire [9:0]  in_addr, out_addr;
    reg  [7:0]  in_q;
    wire [7:0]  out_data;
    wire [31:0] cnt_macs;
    cnn_conv dut (.clk(clk), .rst(rst), .start(start), .cin(CIN[5:0]), .cout(COUT[5:0]), .k(K[3:0]),
        .len(LEN[7:0]), .pad(PAD[2:0]), .pofs(POFS[12:0]), .wofs(WOFS[12:0]), .busy(busy), .done(done),
        .pm_addr_a(pm_addr_a), .pm_q_a(pm_q_a), .pm_addr_b(pm_addr_b), .pm_q_b(pm_q_b),
        .in_addr(in_addr), .in_q(in_q), .out_we(out_we), .out_addr(out_addr), .out_data(out_data),
        .cnt_macs(cnt_macs));

    // local memories with 1-clock read latency (as the M9K blocks)
    always @(posedge clk) begin
        pm_q_a <= img[WBLK + pm_addr_a];
        pm_q_b <= img[WBLK + pm_addr_b];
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
        $display("conv%0d: %0dx%0d -> %0dx%0d (k=%0d): 32 beats x %0d outputs compared", LAYER, CIN, LEN, COUT, LEN / 2,
                 K, N_OUT);
        $display("   %0d MACs per beat, %0d clock cycles per beat (%5.3f cycles per MAC)", cnt_macs, cyc_sum / 32,
                 (cyc_sum / 32.0) / cnt_macs);
        $display("   input values loaded per beat: %0d (check: conv1 128, conv2 512, conv3 512)", N_IN);
        if (errors == 0) $display("CONV%0d: PASS", LAYER); else $display("CONV%0d: FAIL (%0d errors)", LAYER, errors);
        $finish;
    end
endmodule
