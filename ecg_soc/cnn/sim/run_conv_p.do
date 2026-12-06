# Step 4.2 - convolution engine with P MAC lanes: conv1, conv2, conv3 for P = 1, 2, 4, 8, 16.
# Needs cnn/sim/data from step 3 (q0/p1/p2/p3_expected.hex) and step 4.1 (wlane_P*.hex, wparam.hex).
# Run from the ecg_soc folder:  vsim -c -do cnn/sim/run_conv_p.do
vlib work
vlog -timescale "1ns/1ps" +incdir+cnn/rtl cnn/rtl/mac_unit.v cnn/rtl/requant.v cnn/rtl/cnn_conv_p.v cnn/sim/tb_conv_p.v
vsim -c -onfinish stop -gP=1 -gLAYER=1 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=1 -gLAYER=2 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=1 -gLAYER=3 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=2 -gLAYER=1 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=2 -gLAYER=2 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=2 -gLAYER=3 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=4 -gLAYER=1 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=4 -gLAYER=2 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=4 -gLAYER=3 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=8 -gLAYER=1 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=8 -gLAYER=2 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=8 -gLAYER=3 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=16 -gLAYER=1 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=16 -gLAYER=2 work.tb_conv_p
run -all
quit -sim
vsim -c -onfinish stop -gP=16 -gLAYER=3 work.tb_conv_p
run -all
quit -sim
quit -f
