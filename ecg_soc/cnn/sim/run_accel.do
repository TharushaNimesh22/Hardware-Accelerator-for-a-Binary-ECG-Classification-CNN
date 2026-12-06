# Step 3.6 - complete CNN accelerator, end to end on the shared-memory image. From the ecg_soc folder:
#   vsim -c -do cnn/sim/run_accel.do
# Run 1: no stalls (clean numbers).  Run 2: 30 % random grant stalls (busy arbiter).
vlib work
vlog -timescale "1ns/1ps" cnn/rtl/shm_port_model.v cnn/rtl/mac_unit.v cnn/rtl/requant.v cnn/rtl/cnn_frontend.v cnn/rtl/cnn_conv.v cnn/rtl/cnn_fc.v cnn/rtl/cnn_accel.v cnn/sim/tb_accel.v
echo "===== run 1: no stalls ====="
vsim -c -onfinish stop work.tb_accel
run -all
quit -sim
echo "===== run 2: 30 % random grant stalls ====="
vsim -c -onfinish stop -gSTALL_PCT=30 work.tb_accel
run -all
quit -sim
quit -f
