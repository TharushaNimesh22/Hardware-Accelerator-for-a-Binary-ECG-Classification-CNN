# Step 3.0 - shared-memory layout check.  Run from the ecg_soc folder:
#   vsim -c -do cnn/sim/run_shm_check.do
vlib work
vlog -timescale "1ns/1ps" cnn/rtl/shm_port_model.v cnn/sim/tb_shm_check.v
vsim -c work.tb_shm_check
run -all
quit -f
