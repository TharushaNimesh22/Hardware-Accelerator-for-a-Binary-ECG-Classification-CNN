// ============================================================================
// Fully connected engine with P parallel MAC lanes                        (step 4.3)
//
//   for g in 0..G-1                       (G = ceil(cout / P) groups, lane j: o = g*P + j)
//     read bias, M, sh of the nv valid lanes
//     for i in 0..cin-1:  acc[j] += W[g*P+j][i] * in[i]        (all lanes, one clock)
//     shadow registers -> shared requant, one output per clock  (cin >= P always: 516, 32)
//
//   mode 0 : ReLU, int8   (fc1: 516 -> 32)       mode 2 : int16 (fc2: 32 -> 2 logits)
// Weights come from the P lanes (cnn_wmem): lane address = lbase + g*cin + i.
// Same structure and bit-exactness argument as cnn_conv_p.
// ============================================================================
module cnn_fc_p #(
    parameter P = 1
)(
    input             clk,
    input             rst,
    input             start,          // pulse
    input      [9:0]  cin,            // inputs  (516 or 32)
    input      [5:0]  cout,           // outputs (32 or 2)
    input      [1:0]  mode,           // requant mode: 0 = ReLU int8, 2 = int16
    input      [7:0]  pbase,          // param RAM: first word of the layer
    input      [14:0] lbase,          // weight lanes: first address of the layer
    output reg        busy,
    output reg        done,           // 1-clock pulse
    output     [14:0] w_addr,
    input  [8*P-1:0]  w_q,
    output reg [7:0]  p_addr,
    input      [31:0] p_q,
    output     [9:0]  in_addr,
    input      [7:0]  in_q,
    output reg        out_we,
    output reg [5:0]  out_addr,
    output reg [15:0] out_data,       // int8 (mode 0, sign-extended) or int16 (mode 2)
    output reg [31:0] cnt_macs
);
    localparam S_IDLE = 3'd0, S_PRM = 3'd1, S_RUN = 3'd2, S_DRAIN = 3'd3;
    reg [2:0] state;

    //  group parameters
    reg  [5:0]  g_o, nv;
    reg  signed [31:0] bias_cur [0:P-1];
    reg  [15:0] m_cur  [0:P-1];
    reg  [5:0]  sh_cur [0:P-1];
    reg  [5:0]  pc, pc1, pc2;
    reg         pv1, pv2;

    //  stage A
    reg  [9:0]  i;
    reg  [14:0] w_row;                // lbase + g * cin
    reg  [5:0]  out_cnt;
    reg  [5:0]  drain_left;
    wire        last_i = (i == cin - 1);
    wire        issue  = (state == S_RUN);          // cin >= P: the serialiser is always free in time
    assign w_addr  = w_row + i;
    assign in_addr = i;

    //  stage B: P MAC lanes
    reg         vB, firstB, lastB;
    reg  [5:0]  oB, nvB;
    wire [32*P-1:0] acc;              // lane j accumulator in bits 32j+31:32j
    genvar j;
    generate
        for (j = 0; j < P; j = j + 1) begin : g_mac
            mac_unit u_mac (.clk(clk), .clear(vB && firstB), .en(vB), .bias(bias_cur[j]),
                            .a(w_q[8*j +: 8]), .b(in_q), .acc(acc[32*j +: 32]));
        end
    endgenerate

    // stage C: shadow registers
    reg         vC;
    reg  [5:0]  oC, nvC;
    reg  signed [31:0] sh_acc [0:P-1];
    reg  [15:0] sh_m  [0:P-1];
    reg  [5:0]  sh_sh [0:P-1];
    reg  [5:0]  sh_o, sidx;

    //  requant (shared)
    reg         rq_v;
    reg  signed [31:0] rq_acc;
    reg  [15:0] rq_m;  reg [5:0] rq_sh, rq_o, oR1, oR2;
    wire        rq_ov;
    wire signed [15:0] rq_y;
    requant u_rq (.clk(clk), .in_valid(rq_v), .acc(rq_acc), .m(rq_m), .sh(rq_sh), .mode(mode),
                  .out_valid(rq_ov), .y(rq_y));

    integer q;
    always @(posedge clk) begin
        done <= 1'b0; out_we <= 1'b0; rq_v <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; vB <= 1'b0; vC <= 1'b0; pv1 <= 1'b0; pv2 <= 1'b0;
            drain_left <= 0; cnt_macs <= 0;
        end else begin
            // A -> B
            vB <= issue;
            if (issue) begin firstB <= (i == 0); lastB <= last_i; oB <= g_o; nvB <= nv; end
            if (vB) cnt_macs <= cnt_macs + nvB;
            // ---------------- B -> C
            vC <= vB && lastB;  oC <= oB;  nvC <= nvB;
            //  serialiser
            if (drain_left != 0) begin
                rq_v <= 1'b1; rq_acc <= sh_acc[sidx]; rq_m <= sh_m[sidx]; rq_sh <= sh_sh[sidx];
                rq_o <= sh_o + sidx; sidx <= sidx + 1'b1; drain_left <= drain_left - 1'b1;
            end
            if (vC) begin
                for (q = 0; q < P; q = q + 1) begin sh_acc[q] <= acc[32*q +: 32]; sh_m[q] <= m_cur[q]; sh_sh[q] <= sh_cur[q]; end
                sh_o <= oC; sidx <= 0; drain_left <= nvC;
            end
            //  output
            oR1 <= rq_o;  oR2 <= oR1;
            if (rq_ov) begin
                out_we <= 1'b1; out_addr <= oR2; out_data <= rq_y; out_cnt <= out_cnt + 1'b1;
            end
            //  param reads (2 clocks latency)
            pv1 <= 1'b0; pv2 <= pv1; pc2 <= pc1;
            if (pv2) begin
                if (!pc2[0]) bias_cur[pc2 >> 1] <= p_q;
                else begin m_cur[pc2 >> 1] <= p_q[15:0]; sh_cur[pc2 >> 1] <= p_q[21:16]; end
            end

            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; g_o <= 0; w_row <= lbase; out_cnt <= 0; cnt_macs <= 0;
                nv <= (cout < P) ? cout : P[5:0]; pc <= 0; state <= S_PRM;
            end
            S_PRM: begin
                if (pc < {nv, 1'b0}) begin
                    p_addr <= pbase + {g_o, 1'b0} + pc; pv1 <= 1'b1; pc1 <= pc; pc <= pc + 1'b1;
                end else if (!pv1 && !pv2) begin
                    state <= S_RUN; i <= 0;
                end
            end
            S_RUN: begin
                if (!last_i) i <= i + 1'b1;
                else if (g_o + P >= cout) state <= S_DRAIN;
                else begin
                    g_o <= g_o + P; w_row <= w_row + cin; pc <= 0; state <= S_PRM;
                    nv <= (cout - g_o - P < P) ? cout - g_o - P : P[5:0];
                end
            end
            S_DRAIN: if (out_cnt == cout) begin state <= S_IDLE; busy <= 1'b0; done <= 1'b1; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
