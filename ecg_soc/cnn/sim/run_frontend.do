# Step 3.2 - CNN front end (weight load, descriptor, window, quantisation). From the ecg_soc folder:
#   vsim -c -do cnn/sim/run_frontend.do
# Runs twice: with 30 % random grant stalls (busy arbiter) and with no stalls (clean cycle counts).
vlib work
vlog -timescale "1ns/1ps" cnn/rtl/shm_port_model.v cnn/rtl/requant.v cnn/rtl/cnn_frontend.v cnn/sim/tb_frontend.v
echo "===== run 1: 30 % random grant stalls ====="
vsim -c -onfinish stop work.tb_frontend
run -all
quit -sim
echo "===== run 2: no stalls ====="
vsim -c -onfinish stop -gSTALL_PCT=0 work.tb_frontend
run -all
quit -sim
quit -f
