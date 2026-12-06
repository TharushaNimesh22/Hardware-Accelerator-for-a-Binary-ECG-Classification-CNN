create_clock -name CLOCK_50 -period 20.000 [get_ports CLOCK_50]
derive_clock_uncertainty
set_false_path -from [get_ports {KEY[*] UART_RXD GPIO_UART_RX}]
set_false_path -to   [get_ports {UART_TXD GPIO_UART_TX LEDR[*] LEDG[*]}]
