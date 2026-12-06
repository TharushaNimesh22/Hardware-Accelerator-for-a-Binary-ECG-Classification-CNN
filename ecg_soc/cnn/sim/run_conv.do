# Step 3.3 - convolution engine on conv1, conv2 and conv3. From the ecg_soc folder:
#   vsim -c -do cnn/sim/run_conv.do
vlib work
vlog -timescale "1ns/1ps" cnn/rtl/mac_unit.v cnn/rtl/requant.v cnn/rtl/cnn_conv.v cnn/sim/tb_conv.v
echo "===== conv1 ====="
vsim -c -onfinish stop -gLAYER=1 work.tb_conv
run -all
quit -sim
echo "===== conv2 ====="
vsim -c -onfinish stop -gLAYER=2 work.tb_conv
run -all
quit -sim
echo "===== conv3 ====="
vsim -c -onfinish stop -gLAYER=3 work.tb_conv
run -all
quit -sim
quit -f
