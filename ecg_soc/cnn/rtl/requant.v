// ============================================================================
// Requantisation unit                                 (CNN accelerator, step 3.1)
//
//   y = clamp( (acc * M + 2^(sh-1)) >> sh , lo, hi )     (>> = arithmetic shift, i.e. floor)
//
//   mode 0 : ReLU + int8   -> [0, 127]        (conv1-3, fc1)
//   mode 1 : int8          -> [-128, 127]     (input and RR quantisation)
//   mode 2 : int16         -> [-32768, 32767] (fc2 logits)
//
// Bit-exact with rq() of the Python integer model.  Two pipeline stages
// (multiply | round-shift-clamp), so a new value can enter every clock.
// Widths: acc int32 x M (16-bit unsigned, < 2^15) -> 48-bit product;
// sh = 1..47 supported (the current model uses 16..27).
// ============================================================================
module requant (
    input                    clk,
    input                    in_valid,
    input  signed [31:0]     acc,
    input         [15:0]     m,
    input         [5:0]      sh,
    input         [1:0]      mode,
    output reg               out_valid,
    output reg signed [15:0] y
);
    // ---- stage 1: multiply (DSP blocks)
    reg signed [47:0] prod;
    reg        [5:0]  sh1;
    reg        [1:0]  mode1;
    reg               v1;
    always @(posedge clk) begin
        v1    <= in_valid;
        prod  <= acc * $signed({1'b0, m});
        sh1   <= sh;
        mode1 <= mode;
    end

    // ---- stage 2: round, arithmetic shift, clamp
    wire signed [48:0] half    = $signed(49'd1 << (sh1 - 6'd1));
    wire signed [48:0] rounded = $signed({prod[47], prod}) + half;
    wire signed [48:0] shifted = rounded >>> sh1;
    wire signed [48:0] lo = (mode1 == 2'd0) ? 49'sd0   : (mode1 == 2'd1) ? -49'sd128 : -49'sd32768;
    wire signed [48:0] hi = (mode1 == 2'd2) ? 49'sd32767 : 49'sd127;
    always @(posedge clk) begin
        out_valid <= v1;
        y <= (shifted < lo) ? lo[15:0] : (shifted > hi) ? hi[15:0] : shifted[15:0];
    end
endmodule
