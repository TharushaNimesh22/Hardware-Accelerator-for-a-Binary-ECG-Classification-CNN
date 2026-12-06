// DE2-115 top level: 50 MHz clock, KEY0 = reset, UART to PC, LEDs
// UART is available on BOTH the RS-232 DB9 port and the GPIO header (3.3 V TTL):
//   GPIO_UART_TX  = GPIO[0] (JP5 pin 1)  -> USB-UART module RXD (e.g. CP2102)
//   GPIO_UART_RX  = GPIO[1] (JP5 pin 2)  <- USB-UART module TXD
//   GND           = JP5 pin 12 or 30     -- module GND
module de2_115_top #(
    parameter CNN_P = 1                   // CNN MAC lanes; Quartus: set_parameter -name CNN_P <P>
)(
    input         CLOCK_50,
    input  [3:0]  KEY,          // active low push buttons
    input         UART_RXD,     // RS-232: PC -> FPGA
    output        UART_TXD,     // RS-232: FPGA -> PC
    output        GPIO_UART_TX, // GPIO[0]: FPGA -> USB-UART module
    input         GPIO_UART_RX, // GPIO[1]: USB-UART module -> FPGA (weak pull-up in .qsf)
    output [17:0] LEDR,
    output [8:0]  LEDG
);
    // synchronous reset from KEY0 (held for a few cycles after release)
    reg [3:0] rst_sh = 4'hF;
    always @(posedge CLOCK_50) rst_sh <= {rst_sh[2:0], ~KEY[0]};
    wire rst = |rst_sh;

    wire tx;
    assign UART_TXD     = tx;           // same serial data on both connectors
    assign GPIO_UART_TX = tx;
    wire rx = UART_RXD & GPIO_UART_RX;  // idle level is 1 on both, so either can drive

    soc #(.CLKS_PER_BIT(434), .CNN_P(CNN_P)) u_soc (   // 50e6 / 115200 = 434
        .clk(CLOCK_50), .rst(rst),
        .uart_tx(tx), .uart_rx(rx),
        .ledr(LEDR), .ledg(LEDG)
    );
endmodule
