// ============================================================================
// Convolution engine: Conv1d + ReLU + MaxPool(2), one MAC per clock   (step 3.3)
//
// Generic: the layer shape comes from the inputs (cin, cout, k, len, pad) and
// the location of its bias/M/shift and weights in the local parameter memory.
//
//   for co   in 0..cout-1                       (bias, M, sh read once per co)
//     for l  in 0..len-1                        (pre-pool position)
//       acc = bias + sum_ci sum_kk W[co][ci][kk] * in[ci][l+kk-pad]   (zero padding)
//       y[l] = requant(acc, M, sh) with ReLU    (int8, 0..127)
//     out[co][l/2] = max(y[l], y[l+1])          (written once, after pooling)
//
// Output-stationary: the accumulator stays in a register (no partial sums are
// stored), the pre-pool map is never stored, each pooled value is written once.
// Activations are int8, channel-major: in[ci*len + p], out[co*len/2 + l/2].
//
// Pipeline (no bubbles inside a channel):
//   A: address generation  ->  B: memory data, MAC  ->  C: requant (2 stages)  ->  max-pool, write
// ============================================================================
module cnn_conv (
    input             clk,
    input             rst,
    input             start,          // pulse
    input      [5:0]  cin,            // input channels   (1..32)
    input      [5:0]  cout,           // output channels  (1..32)
    input      [3:0]  k,              // kernel size      (5 or 7)
    input      [7:0]  len,            // input length     (128, 64, 32) - even
    input      [2:0]  pad,            // zero padding     (k/2)
    input      [12:0] pofs,           // parameter memory: word offset of bias/M/shift
    input      [12:0] wofs,           // parameter memory: word offset of the weights
    output reg        busy,
    output reg        done,           // 1-clock pulse
    // local parameter memory (1-clock read latency)
    output     [12:0] pm_addr_a,      // weights   (driven by stage A, data in stage B)
    input      [31:0] pm_q_a,
    output reg [12:0] pm_addr_b,      // bias / M / shift
    input      [31:0] pm_q_b,
    // input activation buffer (1-clock read latency)
    output     [9:0]  in_addr,        // (driven by stage A, data in stage B)
    input      [7:0]  in_q,
    // output activation buffer
    output reg        out_we,
    output reg [9:0]  out_addr,
    output reg [7:0]  out_data,
    // statistics
    output reg [31:0] cnt_macs
);
    localparam S_IDLE = 3'd0, S_P0 = 3'd1, S_P1 = 3'd2, S_P2 = 3'd3, S_P3 = 3'd4, S_RUN = 3'd5, S_DRAIN = 3'd6;
    reg [2:0] state;

    // ------------------------------------------------------------------ stage A: loop counters
    reg  [5:0]  co, ci;
    reg  [7:0]  l;
    reg  [3:0]  kk;
    reg  [9:0]  ci_base;              // ci * len
    reg  [15:0] w_row;                // co * cin * k   (weight index of the channel)
    reg  [15:0] w_cik;                // ci * k
    reg  [15:0] ck;                   // cin * k
    reg  signed [31:0] bias_cur;
    reg  [15:0] m_cur;
    reg  [5:0]  sh_cur;
    reg  [15:0] n_out, out_cnt;       // pooled outputs expected / written

    wire signed [9:0] p   = $signed({2'b00, l}) + $signed({6'b0, kk}) - $signed({7'b0, pad});
    wire        x_ok      = (p >= 0) && (p < $signed({2'b00, len}));
    wire [15:0] w_idx     = w_row + w_cik + kk;                       // weight index in the layer
    wire        first     = (ci == 0) && (kk == 0);
    wire        last_ci   = (ci == cin - 1);
    wire        last_k    = (kk == k - 1);
    wire        last      = last_ci && last_k;
    wire        last_l    = (l == len - 1);
    wire        issue     = (state == S_RUN);
    // memory addresses come straight from stage A, so the (registered) memory data
    // arrives in stage B, aligned with the stage-B control registers
    assign pm_addr_a = wofs + w_idx[15:2];
    assign in_addr   = ci_base + p[9:0];

    // ------------------------------------------------------------------ stage B
    reg         vB, firstB, lastB, xokB;
    reg  [1:0]  bselB;
    reg  [7:0]  lB;   reg [5:0] coB;
    reg  signed [31:0] biasB;
    reg  [15:0] mB;   reg [5:0] shB;
    wire signed [7:0] w_byte = (bselB == 2'd0) ? pm_q_a[7:0]   : (bselB == 2'd1) ? pm_q_a[15:8] :
                               (bselB == 2'd2) ? pm_q_a[23:16] :                  pm_q_a[31:24];
    wire signed [7:0] x_val  = xokB ? in_q : 8'sd0;
    wire signed [31:0] acc;
    mac_unit u_mac (.clk(clk), .clear(vB && firstB), .en(vB), .bias(biasB), .a(w_byte), .b(x_val), .acc(acc));

    // ------------------------------------------------------------------ stage C: requant
    reg         vC;
    reg  [7:0]  lC;   reg [5:0] coC;
    reg  [15:0] mC;   reg [5:0] shC;
    wire        rq_ov;
    wire signed [15:0] rq_y;
    requant u_rq (.clk(clk), .in_valid(vC), .acc(acc), .m(mC), .sh(shC), .mode(2'd0),
                  .out_valid(rq_ov), .y(rq_y));
    reg  [7:0]  lR1, lR2;  reg [5:0] coR1, coR2;     // tags through the 2 requant stages

    // ------------------------------------------------------------------ max-pool
    reg  [7:0]  y_even;
    wire [7:0]  half_len = len >> 1;

    always @(posedge clk) begin
        done <= 1'b0; out_we <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; vB <= 1'b0; vC <= 1'b0; cnt_macs <= 0;
        end else begin
            // ---------------- stage A -> B (issue one MAC per clock in S_RUN)
            vB <= issue;
            if (issue) begin
                firstB <= first; lastB <= last; xokB <= x_ok; bselB <= w_idx[1:0];
                lB <= l; coB <= co; biasB <= bias_cur; mB <= m_cur; shB <= sh_cur;
            end
            // ---------------- stage B -> C
            vC  <= vB && lastB;
            lC  <= lB;  coC <= coB;  mC <= mB;  shC <= shB;
            if (vB) cnt_macs <= cnt_macs + 1;
            // ---------------- requant tags
            lR1 <= lC; coR1 <= coC; lR2 <= lR1; coR2 <= coR1;
            // ---------------- max-pool + write
            if (rq_ov) begin
                if (!lR2[0]) y_even <= rq_y[7:0];
                else begin
                    out_we   <= 1'b1;
                    out_addr <= coR2 * half_len + (lR2 >> 1);
                    out_data <= ($signed(rq_y[7:0]) > $signed(y_even)) ? rq_y[7:0] : y_even;
                    out_cnt  <= out_cnt + 1'b1;
                end
            end

            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; co <= 0; w_row <= 0; ck <= cin * k; cnt_macs <= 0;
                n_out <= cout * (len >> 1); out_cnt <= 0;
                state <= S_P0;
            end
            // ---------------- per output channel: read bias, then M | sh (port B, 1-clock latency): 4 cycles
            S_P0: begin pm_addr_b <= pofs + {co, 1'b0};        state <= S_P1; end
            S_P1: begin pm_addr_b <= pofs + {co, 1'b0} + 1'b1; state <= S_P2; end
            S_P2: begin bias_cur <= pm_q_b;                                  state <= S_P3; end
            S_P3: begin m_cur <= pm_q_b[15:0]; sh_cur <= pm_q_b[21:16];        state <= S_RUN;
                        l <= 0; ci <= 0; kk <= 0; ci_base <= 0; w_cik <= 0; end
            S_RUN: begin
                if (!last_k) kk <= kk + 1'b1;
                else begin
                    kk <= 0;
                    if (!last_ci) begin ci <= ci + 1'b1; ci_base <= ci_base + len; w_cik <= w_cik + k; end
                    else begin
                        ci <= 0; ci_base <= 0; w_cik <= 0;
                        if (!last_l) l <= l + 1'b1;
                        else if (co == cout - 1) state <= S_DRAIN;
                        else begin co <= co + 1'b1; w_row <= w_row + ck; state <= S_P0; end
                    end
                end
            end
            S_DRAIN: if (out_cnt == n_out) begin state <= S_IDLE; busy <= 1'b0; done <= 1'b1; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
