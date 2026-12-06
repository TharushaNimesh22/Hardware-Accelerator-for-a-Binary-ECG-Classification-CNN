# Full-system simulation (PicoRV32 + shared memory + arbiter + Pan-Tompkins + CNN + UART).
# Run from the ecg_soc folder:  vsim -c -do sim/run_sim.do > sim/run.log
vlib work
vlog sim/tb_soc.v rtl/soc.v rtl/picorv32.v rtl/pan_tompkins_accel.v rtl/shm_arbiter.v rtl/uart_tx.v rtl/uart_rx.v cnn/rtl/cnn_accel.v cnn/rtl/cnn_frontend.v cnn/rtl/cnn_conv.v cnn/rtl/cnn_fc.v cnn/rtl/mac_unit.v cnn/rtl/requant.v
vsim -c work.tb_soc
run -all
quit -f
