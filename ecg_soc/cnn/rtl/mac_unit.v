// ============================================================================
// MAC unit: int8 x int8 -> int32 accumulate          (CNN accelerator, step 3.1)
//
//   clear = 1 : acc <= bias            + (en ? a*b : 0)    (start a new output)
//   clear = 0 : acc <= acc             + (en ? a*b : 0)
//
// One multiply-accumulate per clock, result in acc one cycle later.
// 32 bits are enough: the largest sum in the model is fc1 with 516 products of
// |127 x 128| plus a bias, about 2^23.  Quartus maps a*b to one 9x9 DSP element.
// ============================================================================
module mac_unit (
    input                    clk,
    input                    clear,      // load bias (first term of an output)
    input                    en,         // add a*b this cycle
    input  signed [31:0]     bias,
    input  signed [7:0]      a,          // weight
    input  signed [7:0]      b,          // activation
    output reg signed [31:0] acc
);
    wire signed [15:0] prod = a * b;
    always @(posedge clk)
        acc <= (clear ? bias : acc) + (en ? {{16{prod[15]}}, prod} : 32'sd0);
endmodule
