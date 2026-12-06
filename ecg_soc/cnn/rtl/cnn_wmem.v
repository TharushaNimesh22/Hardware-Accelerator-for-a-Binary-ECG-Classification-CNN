// ============================================================================
// CNN accelerator: local weight memory with P lanes + re-ordering loader   (step 4.1)
//
// LOAD side (during LOAD_WEIGHTS): the front end pushes the words of the weight block, in
// order, as they arrive from shared memory (ld_push / ld_word).  A 4-word FIFO decouples the
// memory from the unpacker; the front end may have at most 4 words "in flight + queued"
// (it counts ld_pop pulses).  Per popped word (word index widx):
//   header word (widx < 16)      : skipped (the front end keeps the header constants), 1 clock
//   param word of a layer        : written to the param RAM at PB_L + (widx - POFS_L), 1 clock
//   weight word of a layer       : 4 int8 weights, written ONE BYTE PER CLOCK into the lanes:
//        lane = co mod P,  address = LB_L + (co div P) * CK_L + r       (r = ci*k + kk)
//        maintained with counters (r, lane, row base) - no division.             4 clocks
// The weight block in shared memory keeps its row-major format (same as the C model).
//
// READ side (engines): one lane address -> P weights at once, w_q[8j+7:8j] = lane j,
// i.e. the weights of output channels co = g*P + j for the group g.  1-clock latency.
// Param RAM: p_addr -> p_q, 1-clock latency.
// Load and engine reads never overlap, so each lane is a single-port RAM.
// ============================================================================
module cnn_wmem #(
    parameter P = 1                                   // MAC lanes: 1, 2, 4, 8, 16
)(
    input              clk,
    input              rst,
    // ---- load side
    input              ld_start,                      // pulse: a new weight block begins
    input              ld_push,                       // word received from shared memory
    input      [31:0]  ld_word,
    output reg         ld_pop,                        // pulse: one FIFO entry consumed
    output             ld_busy,                       // words queued or bytes still being written
    output reg [15:0]  ld_words,                      // words consumed since ld_start
    // ---- engine side
    input      [14:0]  w_addr,                        // lane address
    output     [8*P-1:0] w_q,                         // P weights (lane j in bits 8j+7:8j)
    input      [7:0]   p_addr,
    output reg [31:0]  p_q
);
    `include "cnn_layout.vh"

    // ------------------------------------------------------------------ 4-word input FIFO
    reg  [31:0] fifo [0:3];
    reg  [1:0]  f_wp, f_rp;
    reg  [2:0]  f_cnt;

    // ------------------------------------------------------------------ unpacker state
    reg  [31:0] sreg;                 // bytes of the current weight word (byte 0 in [7:0])
    reg  [2:0]  bcnt;                 // bytes left to write (0..4)
    reg  [9:0]  r, ck;                // position in the row, row length of the layer
    reg  [4:0]  lane;                 // current lane (co mod P)
    reg  [14:0] row_base;             // LB_L + (co div P) * CK_L

    // region of the word at the FIFO head (word index = ld_words)
    wire [15:0] wi = ld_words;
    wire is_p1 = wi >= POFS1 && wi < WOFS1,  is_w1 = wi >= WOFS1 && wi < POFS2;
    wire is_p2 = wi >= POFS2 && wi < WOFS2,  is_w2 = wi >= WOFS2 && wi < POFS3;
    wire is_p3 = wi >= POFS3 && wi < WOFS3,  is_w3 = wi >= WOFS3 && wi < POFS4;
    wire is_p4 = wi >= POFS4 && wi < WOFS4,  is_w4 = wi >= WOFS4 && wi < POFS5;
    wire is_p5 = wi >= POFS5 && wi < WOFS5,  is_w5 = wi >= WOFS5 && wi < WB_WORDS;
    wire is_w  = is_w1 | is_w2 | is_w3 | is_w4 | is_w5;
    wire is_p  = is_p1 | is_p2 | is_p3 | is_p4 | is_p5;
    wire [15:0] p_wa = is_p1 ? PB1 + (wi - POFS1) : is_p2 ? PB2 + (wi - POFS2) :
                       is_p3 ? PB3 + (wi - POFS3) : is_p4 ? PB4 + (wi - POFS4) : PB5 + (wi - POFS5);
    // first weight word of a layer: restart the lane counters
    wire        w_first = (wi == WOFS1) | (wi == WOFS2) | (wi == WOFS3) | (wi == WOFS4) | (wi == WOFS5);
    wire [9:0]  w_ck    = is_w1 ? L1_CK : is_w2 ? L2_CK : is_w3 ? L3_CK : is_w4 ? L4_CK : L5_CK;
    wire [14:0] w_lb    = is_w1 ? LB1   : is_w2 ? LB2   : is_w3 ? LB3   : is_w4 ? LB4   : LB5;

    // pop the next word when no byte is pending, or the last byte is written in this clock
    wire        pop = (f_cnt != 0) && (bcnt <= 3'd1);
    wire [31:0] head = fifo[f_rp];
    assign ld_busy = (f_cnt != 0) || (bcnt != 0);

    // byte write (from the byte register) this clock
    wire        b_we   = (bcnt != 0);
    wire [14:0] b_addr = row_base + r;

    // ------------------------------------------------------------------ param RAM
    reg  [31:0] pram [0:PWORDS-1];
    always @(posedge clk) begin
        if (pop && is_p) pram[p_wa] <= head;
        p_q <= pram[p_addr];
    end

    // ------------------------------------------------------------------ P weight lanes
    wire [14:0] lane_a = b_we ? b_addr : w_addr;       // load and engine reads never overlap
    genvar j;
    generate
        for (j = 0; j < P; j = j + 1) begin : g_lane
            wire [7:0] lq;
            cnn_lane_ram #(.DEPTH(LANE_DEPTH)) u_lane (.clk(clk), .we(b_we && lane == j),
                .addr(lane_a), .d(sreg[7:0]), .q(lq));
            assign w_q[8*j +: 8] = lq;
        end
    endgenerate

    // ------------------------------------------------------------------ FIFO + unpacker control
    always @(posedge clk) begin
        ld_pop <= 1'b0;
        if (rst || ld_start) begin
            f_wp <= 0; f_rp <= 0; f_cnt <= 0; bcnt <= 0; ld_words <= 0;
            r <= 0; lane <= 0; row_base <= 0; ck <= L1_CK;
        end else begin
            if (ld_push) begin fifo[f_wp] <= ld_word; f_wp <= f_wp + 1'b1; end
            f_cnt <= f_cnt + ld_push - pop;

            // ---- byte stage: write sreg[7:0], advance (r, lane, row_base)
            if (b_we) begin
                sreg <= sreg >> 8;
                bcnt <= bcnt - 1'b1;
                if (r == ck - 1) begin
                    r <= 0;
                    if (lane == P - 1) begin lane <= 0; row_base <= row_base + ck; end
                    else lane <= lane + 1'b1;
                end else r <= r + 1'b1;
            end

            // ---- pop stage
            if (pop) begin
                f_rp <= f_rp + 1'b1; ld_pop <= 1'b1; ld_words <= ld_words + 1'b1;
                if (is_w) begin
                    sreg <= head; bcnt <= 3'd4;
                    if (w_first) begin r <= 0; lane <= 0; row_base <= w_lb; ck <= w_ck; end
                end
            end
        end
    end
endmodule
