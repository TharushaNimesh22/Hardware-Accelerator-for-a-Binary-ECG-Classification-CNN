# Step 4.1 - weight lanes + re-ordering loader, for P = 1, 2, 4, 8, 16 (30 % grant stalls).
# Run from the ecg_soc folder:  vsim -c -do cnn/sim/run_wmem.do
vlib work
vlog -timescale "1ns/1ps" +incdir+cnn/rtl cnn/rtl/cnn_lane_ram.v cnn/rtl/cnn_wmem.v cnn/sim/tb_wmem.v
vsim -c -onfinish stop -gP=1 -gSTALL_PCT=30 work.tb_wmem
run -all
quit -sim
vsim -c -onfinish stop -gP=2 -gSTALL_PCT=30 work.tb_wmem
run -all
quit -sim
vsim -c -onfinish stop -gP=4 -gSTALL_PCT=30 work.tb_wmem
run -all
quit -sim
vsim -c -onfinish stop -gP=8 -gSTALL_PCT=30 work.tb_wmem
run -all
quit -sim
vsim -c -onfinish stop -gP=16 -gSTALL_PCT=30 work.tb_wmem
run -all
quit -sim
quit -f
