// ============================================================================
// Convolution engine with P parallel MAC lanes: Conv1d + ReLU + MaxPool(2)     (step 4.2)
//
// Output-channel parallel: the P lanes compute P output channels of one "group" at once.
//   for g  in 0..G-1                     (G = ceil(cout / P) groups, lanes j: co = g*P + j)
//     read bias, M, sh of the nv valid lanes          (nv = min(P, cout - g*P))
//     for l in 0..len-1                               (pre-pool position)
//       for ci, kk:  acc[j] += W[g*P+j][ci][kk] * in[ci][l+kk-pad]     (all lanes, one clock)
//           - ONE activation read per clock, broadcast to every lane
//           - ONE lane address per clock, the weight memory returns P weights (cnn_wmem)
//       when the sums are complete: copy the P accumulators to SHADOW registers; the single
//       requant unit converts them one per clock (lane 0 .. nv-1) while the lanes already
//       accumulate the next position.  Needs cin*k >= nv; otherwise issue waits (conv1, P >= 8).
//     max-pool: one "even" register per lane; out[co][l/2] = max(y[l], y[l+1]), written once.
//
// Every output is the same sum in the same order as the P = 1 engine -> bit-exact for any P.
// Pipeline:  A address -> B lane MACs -> C capture to shadow -> serialise -> requant (2) -> pool/write
// ============================================================================
module cnn_conv_p #(
    parameter P = 1
)(
    input             clk,
    input             rst,
    input             start,          // pulse
    input      [5:0]  cin,            // input channels   (1..32)
    input      [5:0]  cout,           // output channels  (1..32)
    input      [3:0]  k,              // kernel size      (5 or 7)
    input      [7:0]  len,            // input length     (128, 64, 32) - even
    input      [2:0]  pad,            // zero padding     (k/2)
    input      [7:0]  pbase,          // param RAM: first word of the layer (2 words / channel)
    input      [14:0] lbase,          // weight lanes: first address of the layer
    output reg        busy,
    output reg        done,           // 1-clock pulse
    // weight lanes (cnn_wmem), 1-clock read latency
    output     [14:0] w_addr,
    input  [8*P-1:0]  w_q,
    // param RAM, 1-clock read latency
    output reg [7:0]  p_addr,
    input      [31:0] p_q,
    // input activation buffer, 1-clock read latency
    output     [9:0]  in_addr,
    input      [7:0]  in_q,
    // output activation buffer
    output reg        out_we,
    output reg [9:0]  out_addr,
    output reg [7:0]  out_data,
    // statistics
    output reg [31:0] cnt_macs,       // useful MACs (valid lanes x issued clocks)
    output reg [31:0] cnt_stalls      // clocks the issue waited for the requant serialiser
);
    localparam S_IDLE = 3'd0, S_PRM = 3'd1, S_RUN = 3'd2, S_DRAIN = 3'd3;
    reg [2:0] state;

    //  group parameters
    reg  [5:0]  g_co;                 // first output channel of the group (g * P)
    reg  [5:0]  nv;                   // valid lanes in the group
    reg  signed [31:0] bias_cur [0:P-1];
    reg  [15:0] m_cur  [0:P-1];
    reg  [5:0]  sh_cur [0:P-1];
    reg  [5:0]  pc;                   // param read counter 0 .. 2*nv-1
    reg         pv1, pv2;             // param read in flight: address registered, RAM output registered
    reg  [5:0]  pc1, pc2;             // ... and its index

    // stage A: loop counters
    reg  [5:0]  ci;
    reg  [7:0]  l;
    reg  [3:0]  kk;
    reg  [9:0]  ci_base;              // ci * len
    reg  [14:0] w_row;                // lbase + g * cin * k
    reg  [9:0]  w_cik;                // ci * k
    reg  [9:0]  ck;                   // cin * k
    reg  [15:0] n_out, out_cnt;
    reg  [5:0]  drain_left;           // serialiser: values still to send

    wire signed [9:0] p   = $signed({2'b00, l}) + $signed({6'b0, kk}) - $signed({7'b0, pad});
    wire        x_ok      = (p >= 0) && (p < $signed({2'b00, len}));
    wire        first     = (ci == 0) && (kk == 0);
    wire        last_ci   = (ci == cin - 1);
    wire        last_k    = (kk == k - 1);
    wire        last      = last_ci && last_k;
    wire        last_l    = (l == len - 1);
    // the last MAC of a position may only be issued if the shadow registers are free when its
    // sums arrive (2 clocks later): serialiser has at most 1 value left at that time
    wire        stall     = (state == S_RUN) && last && (drain_left > 6'd3);
    wire        issue     = (state == S_RUN) && !stall;
    assign w_addr  = w_row + w_cik + kk;
    assign in_addr = ci_base + p[9:0];

    //  stage B: P MAC lanes
    reg         vB, firstB, lastB, xokB;
    reg  [7:0]  lB;
    reg  [5:0]  coB, nvB;             // group tags travel with the data (the group may change meanwhile)
    wire signed [7:0] x_val = xokB ? in_q : 8'sd0;
    wire [32*P-1:0] acc;              // lane j accumulator in bits 32j+31:32j
    genvar j;
    generate
        for (j = 0; j < P; j = j + 1) begin : g_mac
            mac_unit u_mac (.clk(clk), .clear(vB && firstB), .en(vB), .bias(bias_cur[j]),
                            .a(w_q[8*j +: 8]), .b(x_val), .acc(acc[32*j +: 32]));
        end
    endgenerate

    //  stage C: shadow registers
    reg         vC;
    reg  [7:0]  lC;
    reg  [5:0]  coC, nvC;
    reg  signed [31:0] sh_acc [0:P-1];
    reg  [15:0] sh_m  [0:P-1];
    reg  [5:0]  sh_sh [0:P-1];
    reg  [7:0]  sh_l;  reg [5:0] sh_co, sh_nv;
    reg  [5:0]  sidx;                 // serialiser index

    // requant (shared)
    reg         rq_v;
    reg  signed [31:0] rq_acc;
    reg  [15:0] rq_m;  reg [5:0] rq_sh;
    reg  [7:0]  rq_l;  reg [5:0] rq_co, rq_j;
    wire        rq_ov;
    wire signed [15:0] rq_y;
    requant u_rq (.clk(clk), .in_valid(rq_v), .acc(rq_acc), .m(rq_m), .sh(rq_sh), .mode(2'd0),
                  .out_valid(rq_ov), .y(rq_y));
    reg  [7:0]  lR1, lR2;  reg [5:0] coR1, coR2, jR1, jR2;

    // max-pool (one even register per lane)
    reg  [7:0]  y_even [0:P-1];
    wire [7:0]  half_len = len >> 1;

    integer q;
    always @(posedge clk) begin
        done <= 1'b0; out_we <= 1'b0; rq_v <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; vB <= 1'b0; vC <= 1'b0; pv1 <= 1'b0; pv2 <= 1'b0;
            drain_left <= 0; cnt_macs <= 0; cnt_stalls <= 0;
        end else begin
            // stage A -> B
            vB <= issue;
            if (issue) begin firstB <= first; lastB <= last; xokB <= x_ok; lB <= l; coB <= g_co; nvB <= nv; end
            if (stall) cnt_stalls <= cnt_stalls + 1;
            if (vB) cnt_macs <= cnt_macs + nvB;
            //  stage B -> C: sums complete one clock after the last MAC
            vC <= vB && lastB;
            lC <= lB; coC <= coB; nvC <= nvB;
            //  serialiser: one shadow value per clock into the requant unit
            if (drain_left != 0) begin
                rq_v <= 1'b1; rq_acc <= sh_acc[sidx]; rq_m <= sh_m[sidx]; rq_sh <= sh_sh[sidx];
                rq_l <= sh_l; rq_co <= sh_co + sidx; rq_j <= sidx;
                sidx <= sidx + 1'b1; drain_left <= drain_left - 1'b1;
            end
            //  capture (after the serialiser statement: it reads the old shadow values)
            if (vC) begin
                for (q = 0; q < P; q = q + 1) begin sh_acc[q] <= acc[32*q +: 32]; sh_m[q] <= m_cur[q]; sh_sh[q] <= sh_cur[q]; end
                sh_l <= lC; sh_co <= coC; sh_nv <= nvC; sidx <= 0; drain_left <= nvC;
            end
            //  requant tags (2 stages), max-pool + write
            lR1 <= rq_l; coR1 <= rq_co; jR1 <= rq_j;
            lR2 <= lR1;  coR2 <= coR1;  jR2 <= jR1;
            if (rq_ov) begin
                if (!lR2[0]) y_even[jR2] <= rq_y[7:0];
                else begin
                    out_we   <= 1'b1;
                    out_addr <= coR2 * half_len + (lR2 >> 1);
                    out_data <= ($signed(rq_y[7:0]) > $signed(y_even[jR2])) ? rq_y[7:0] : y_even[jR2];
                    out_cnt  <= out_cnt + 1'b1;
                end
            end
            // param reads: 2 words per valid lane (bias, M | sh); data 2 clocks after the request
            pv1 <= 1'b0; pv2 <= pv1; pc2 <= pc1;
            if (pv2) begin
                if (!pc2[0]) bias_cur[pc2 >> 1] <= p_q;
                else begin m_cur[pc2 >> 1] <= p_q[15:0]; sh_cur[pc2 >> 1] <= p_q[21:16]; end
            end

            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; g_co <= 0; w_row <= lbase; ck <= cin * k;
                nv <= (cout < P) ? cout : P[5:0];
                n_out <= cout * (len >> 1); out_cnt <= 0; cnt_macs <= 0; cnt_stalls <= 0;
                pc <= 0; state <= S_PRM;
            end
            // per group: read the params of the nv valid lanes (2*nv + 2 clocks)
            S_PRM: begin
                if (pc < {nv, 1'b0}) begin
                    p_addr <= pbase + {g_co, 1'b0} + pc; pv1 <= 1'b1; pc1 <= pc; pc <= pc + 1'b1;
                end else if (!pv1 && !pv2) begin
                    state <= S_RUN; l <= 0; ci <= 0; kk <= 0; ci_base <= 0; w_cik <= 0;
                end
            end
            S_RUN: if (issue) begin
                if (!last_k) kk <= kk + 1'b1;
                else begin
                    kk <= 0;
                    if (!last_ci) begin ci <= ci + 1'b1; ci_base <= ci_base + len; w_cik <= w_cik + k; end
                    else begin
                        ci <= 0; ci_base <= 0; w_cik <= 0;
                        if (!last_l) l <= l + 1'b1;
                        else if (g_co + P >= cout) state <= S_DRAIN;
                        else begin
                            g_co <= g_co + P; w_row <= w_row + ck; pc <= 0; state <= S_PRM;
                            nv <= (cout - g_co - P < P) ? cout - g_co - P : P[5:0];
                        end
                    end
                end
            end
            S_DRAIN: if (out_cnt == n_out) begin state <= S_IDLE; busy <= 1'b0; done <= 1'b1; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
