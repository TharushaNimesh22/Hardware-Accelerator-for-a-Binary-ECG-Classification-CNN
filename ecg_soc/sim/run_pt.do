# Step 5.2: stand-alone test of the Pan-Tompkins accelerator as a shared-memory master.
# Run from the ecg_soc folder:  vsim -c -do sim/run_pt.do
vlib work
vlog sim/tb_pt.v rtl/pan_tompkins_accel.v
vsim -c work.tb_pt
run -all
quit -f
