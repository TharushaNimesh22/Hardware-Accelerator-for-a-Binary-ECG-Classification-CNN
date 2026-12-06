`timescale 1ns/1ps
// Full-system simulation: PicoRV32 + accelerator + UART. Prints what the PC would receive.
// Run from the project root (memory init paths are relative to it).
module tb_soc;
    localparam CPB = 8;                       // fast UART for simulation
    reg clk = 0, rst = 1;
    always #10 clk = ~clk;                    // 50 MHz
    wire tx; wire [17:0] ledr; wire [8:0] ledg;
    parameter CNN_P = 1;                 // CNN MAC lanes (step 4)
    soc #(.CLKS_PER_BIT(CPB), .CNN_P(CNN_P)) dut(.clk(clk), .rst(rst), .uart_tx(tx), .uart_rx(1'b1), .ledr(ledr), .ledg(ledg));
    initial begin repeat (10) @(posedge clk); rst = 0; end

    // UART receiver model
    integer i; reg [7:0] c; reg [8*4-1:0] last4 = 0;
    always begin
        @(negedge tx);
        repeat (CPB + CPB/2) @(posedge clk);
        for (i = 0; i < 8; i = i + 1) begin c[i] = tx; repeat (CPB) @(posedge clk); end
        if (c != 8'h0d) $write("%c", c);
        last4 = {last4[23:0], c};
        if (last4 == "#END") begin #1000; $display("\n[tb] LEDR=%0d LEDG=%b  t=%0t ns", ledr, ledg, $time); $finish; end
    end
    initial begin #2_000_000_000; $display("\n[tb] TIMEOUT"); $finish; end
endmodule
