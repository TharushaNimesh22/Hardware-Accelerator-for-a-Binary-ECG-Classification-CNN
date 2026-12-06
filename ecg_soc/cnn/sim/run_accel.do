# Step 4.3 - complete CNN accelerator with P MAC lanes, end to end on the shared-memory image.
# For P = 1, 2, 4, 8, 16: no stalls, and 30 % random grant stalls (busy arbiter). From the ecg_soc folder:
#   vsim -c -do cnn/sim/run_accel.do
vlib work
vlog -timescale "1ns/1ps" +incdir+cnn/rtl cnn/rtl/shm_port_model.v cnn/rtl/mac_unit.v cnn/rtl/requant.v cnn/rtl/cnn_lane_ram.v cnn/rtl/cnn_wmem.v cnn/rtl/cnn_frontend.v cnn/rtl/cnn_conv_p.v cnn/rtl/cnn_fc_p.v cnn/rtl/cnn_accel.v cnn/sim/tb_accel.v
vsim -c -onfinish stop -gP=1 -gSTALL_PCT=0 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=1 -gSTALL_PCT=30 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=2 -gSTALL_PCT=0 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=2 -gSTALL_PCT=30 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=4 -gSTALL_PCT=0 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=4 -gSTALL_PCT=30 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=8 -gSTALL_PCT=0 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=8 -gSTALL_PCT=30 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=16 -gSTALL_PCT=0 work.tb_accel
run -all
quit -sim
vsim -c -onfinish stop -gP=16 -gSTALL_PCT=30 work.tb_accel
run -all
quit -sim
quit -f
