# Step 3.1 - MAC and requantisation units.  Run from the ecg_soc folder:
#   vsim -c -do cnn/sim/run_units.do
vlib work
vlog -timescale "1ns/1ps" cnn/rtl/mac_unit.v cnn/rtl/requant.v cnn/sim/tb_units.v
vsim -c work.tb_units
run -all
quit -f
