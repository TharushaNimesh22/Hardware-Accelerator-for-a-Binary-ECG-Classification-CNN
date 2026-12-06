// ============================================================================
// Fully connected engine, one MAC per clock                       (step 3.5)
//
//   for o in 0..cout-1:                         (bias, M, sh read once per output)
//       y[o] = requant( bias[o] + sum_i W[o][i] * in[i] , M[o], sh[o] )
//
//   mode 0 : ReLU, int8   (fc1: 516 -> 32)
//   mode 2 : int16        (fc2: 32 -> 2 logits)
//
// The input vector is read from one activation buffer, in[0..cin-1].  For fc1 this
// is conv3's output (512 values) followed by the 4 quantised RR features, which the
// front end writes directly to positions 512..515 - no concatenation copy.
// Weights W[o][i] are stored row-major, so they are read strictly sequentially.
// Same pipeline as the conv engine: A address -> B MAC -> C requant -> write.
// ============================================================================
module cnn_fc (
    input             clk,
    input             rst,
    input             start,          // pulse
    input      [9:0]  cin,            // inputs  (516 or 32)
    input      [5:0]  cout,           // outputs (32 or 2)
    input      [1:0]  mode,           // requant mode: 0 = ReLU int8, 2 = int16
    input      [12:0] pofs,           // parameter memory: word offset of bias/M/shift
    input      [12:0] wofs,           // parameter memory: word offset of the weights
    output reg        busy,
    output reg        done,           // 1-clock pulse
    output     [12:0] pm_addr_a,      // weights (from stage A, data in stage B)
    input      [31:0] pm_q_a,
    output reg [12:0] pm_addr_b,      // bias / M / shift
    input      [31:0] pm_q_b,
    output     [9:0]  in_addr,        // (from stage A, data in stage B)
    input      [7:0]  in_q,
    output reg        out_we,
    output reg [5:0]  out_addr,
    output reg [15:0] out_data,       // int8 (mode 0, sign-extended) or int16 (mode 2)
    output reg [31:0] cnt_macs
);
    localparam S_IDLE = 3'd0, S_P0 = 3'd1, S_P1 = 3'd2, S_P2 = 3'd3, S_P3 = 3'd4, S_RUN = 3'd5, S_DRAIN = 3'd6;
    reg [2:0] state;

    // ------------------------------------------------------------------ stage A
    reg  [5:0]  o;
    reg  [9:0]  i;
    reg  [15:0] w_idx;                // = o * cin + i  (sequential)
    reg  signed [31:0] bias_cur;
    reg  [15:0] m_cur;
    reg  [5:0]  sh_cur;
    reg  [5:0]  out_cnt;
    wire        issue = (state == S_RUN);
    wire        last_i = (i == cin - 1);
    assign pm_addr_a = wofs + w_idx[15:2];
    assign in_addr   = i;

    // ------------------------------------------------------------------ stage B: MAC
    reg         vB, firstB, lastB;
    reg  [1:0]  bselB;
    reg  [5:0]  oB;
    reg  signed [31:0] biasB;
    reg  [15:0] mB;   reg [5:0] shB;
    wire signed [7:0] w_byte = (bselB == 2'd0) ? pm_q_a[7:0]   : (bselB == 2'd1) ? pm_q_a[15:8] :
                               (bselB == 2'd2) ? pm_q_a[23:16] :                  pm_q_a[31:24];
    wire signed [31:0] acc;
    mac_unit u_mac (.clk(clk), .clear(vB && firstB), .en(vB), .bias(biasB), .a(w_byte), .b(in_q), .acc(acc));

    // ------------------------------------------------------------------ stage C: requant
    reg         vC;
    reg  [5:0]  oC, oR1, oR2;
    reg  [15:0] mC;   reg [5:0] shC;
    wire        rq_ov;
    wire signed [15:0] rq_y;
    requant u_rq (.clk(clk), .in_valid(vC), .acc(acc), .m(mC), .sh(shC), .mode(mode),
                  .out_valid(rq_ov), .y(rq_y));

    always @(posedge clk) begin
        done <= 1'b0; out_we <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; vB <= 1'b0; vC <= 1'b0; cnt_macs <= 0;
        end else begin
            // ---------------- A -> B
            vB <= issue;
            if (issue) begin
                firstB <= (i == 0); lastB <= last_i; bselB <= w_idx[1:0]; oB <= o;
                biasB <= bias_cur; mB <= m_cur; shB <= sh_cur;
            end
            // ---------------- B -> C
            vC <= vB && lastB;  oC <= oB;  mC <= mB;  shC <= shB;
            if (vB) cnt_macs <= cnt_macs + 1;
            oR1 <= oC;  oR2 <= oR1;
            // ---------------- output
            if (rq_ov) begin
                out_we <= 1'b1; out_addr <= oR2; out_data <= rq_y; out_cnt <= out_cnt + 1'b1;
            end

            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; o <= 0; w_idx <= 0; out_cnt <= 0; cnt_macs <= 0; state <= S_P0;
            end
            S_P0: begin pm_addr_b <= pofs + {o, 1'b0};        state <= S_P1; end
            S_P1: begin pm_addr_b <= pofs + {o, 1'b0} + 1'b1; state <= S_P2; end
            S_P2: begin bias_cur <= pm_q_b;                   state <= S_P3; end
            S_P3: begin m_cur <= pm_q_b[15:0]; sh_cur <= pm_q_b[21:16]; i <= 0; state <= S_RUN; end
            S_RUN: begin
                w_idx <= w_idx + 1'b1;
                if (!last_i) i <= i + 1'b1;
                else if (o == cout - 1) state <= S_DRAIN;
                else begin o <= o + 1'b1; state <= S_P0; end
            end
            S_DRAIN: if (out_cnt == cout) begin state <= S_IDLE; busy <= 1'b0; done <= 1'b1; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
