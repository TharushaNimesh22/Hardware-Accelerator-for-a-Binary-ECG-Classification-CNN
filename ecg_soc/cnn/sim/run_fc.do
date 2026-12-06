# Step 3.5 - fully connected engine on fc1 and fc2 (+ argmax). From the ecg_soc folder:
#   vsim -c -do cnn/sim/run_fc.do
vlib work
vlog -timescale "1ns/1ps" cnn/rtl/mac_unit.v cnn/rtl/requant.v cnn/rtl/cnn_fc.v cnn/sim/tb_fc.v
echo "===== fc1 ====="
vsim -c -onfinish stop -gLAYER=1 work.tb_fc
run -all
quit -sim
echo "===== fc2 ====="
vsim -c -onfinish stop -gLAYER=2 work.tb_fc
run -all
quit -sim
quit -f
