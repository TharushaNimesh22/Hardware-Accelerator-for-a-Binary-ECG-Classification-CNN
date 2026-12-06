@echo off
rem Step 4.5 - full-system simulation for CNN_P = 1, 2, 4, 8, 16 (same firmware + memory image).
rem Run from the ecg_soc folder:   sim\run_sweep_p.bat          (all P)
rem                                sim\run_sweep_p.bat 4 16     (only some P)
set VSIM=C:\intelFPGA_lite\22.1std\modelsim_ase\win32aloem\vsim.exe
set PS=%*
if "%PS%"=="" set PS=1 2 4 8 16
for %%P in (%PS%) do (
    echo ===== CNN_P = %%P  started %time% =====
    "%VSIM%" -c -do "do sim/run_sim_p.do %%P" > sim\run_4_5_P%%P.log
    findstr /C:"total_cycles" /C:"hw_sw_cnn" /C:"#END" sim\run_4_5_P%%P.log
)
echo ===== done %time% =====
