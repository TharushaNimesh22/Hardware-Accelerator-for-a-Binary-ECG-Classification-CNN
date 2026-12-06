#!/bin/sh
# Run from project root:  sh sim/run_sim.sh   (needs Icarus Verilog; build fw + mem image first)
set -e
iverilog -g2005 -o sim/tb_pt.vvp sim/tb_pt.v rtl/pan_tompkins_accel.v
vvp -n sim/tb_pt.vvp
iverilog -g2005 -I cnn/rtl -o sim/tb_soc.vvp sim/tb_soc.v rtl/soc.v rtl/picorv32.v rtl/pan_tompkins_accel.v rtl/shm_arbiter.v rtl/uart_tx.v rtl/uart_rx.v cnn/rtl/cnn_accel.v cnn/rtl/cnn_frontend.v cnn/rtl/cnn_lane_ram.v cnn/rtl/cnn_wmem.v cnn/rtl/cnn_conv_p.v cnn/rtl/cnn_fc_p.v cnn/rtl/mac_unit.v cnn/rtl/requant.v
vvp -n sim/tb_soc.vvp
