# Step 4.5 - full-system simulation with CNN_P lanes.  Argument: P.  From the ecg_soc folder:
#   vsim -c -do "do sim/run_sim_p.do 16" > sim/run_4_5_P16.log
vlib work
vlog +incdir+cnn/rtl sim/tb_soc.v rtl/soc.v rtl/picorv32.v rtl/pan_tompkins_accel.v rtl/shm_arbiter.v rtl/uart_tx.v rtl/uart_rx.v cnn/rtl/cnn_accel.v cnn/rtl/cnn_frontend.v cnn/rtl/cnn_lane_ram.v cnn/rtl/cnn_wmem.v cnn/rtl/cnn_conv_p.v cnn/rtl/cnn_fc_p.v cnn/rtl/mac_unit.v cnn/rtl/requant.v
vsim -c -gCNN_P=$1 work.tb_soc
run -all
quit -f
