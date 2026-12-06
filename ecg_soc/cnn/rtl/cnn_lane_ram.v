// ============================================================================
// One weight lane of cnn_wmem: single-port RAM, 8 bit x DEPTH, registered read  (step 4.4)
// Written exactly like the Quartus "Single-Port RAM" template, in its own module, so that
// every lane is inferred as M9K block RAM for any P.
// ============================================================================
module cnn_lane_ram #(
    parameter DEPTH = 1024
)(
    input             clk,
    input             we,
    input      [14:0] addr,
    input      [7:0]  d,
    output reg [7:0]  q
);
    (* ramstyle = "M9K" *) reg [7:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[addr] <= d;
        q <= mem[addr];
    end
    // Unused rows must read 0 (idle lanes add 0). FPGA: M9K blocks power up to 0.
    // Simulation only (Quartus would not infer block RAM from a loop-initialised array):
    // synthesis translate_off
    integer z;
    initial for (z = 0; z < DEPTH; z = z + 1) mem[z] = 8'd0;
    // synthesis translate_on
endmodule
