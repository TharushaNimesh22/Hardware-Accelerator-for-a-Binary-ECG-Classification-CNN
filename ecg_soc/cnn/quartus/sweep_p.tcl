# Step 4.4 - compile the STAND-ALONE CNN accelerator for P = 1, 2, 4, 8, 16 and keep the reports.
# Run from the ecg_soc\cnn\quartus folder:
#   C:\intelFPGA_lite\22.1std\quartus\bin64\quartus_sh.exe -t sweep_p.tcl
# Reports go to ecg_soc\dse\cnn_P<P>\ ; then:  python tools\collect_dse.py   (from ecg_soc)
load_package flow
set Ps {1 2 4 8 16}
if {[llength $quartus(args)] > 0} { set Ps $quartus(args) }
project_open cnn_accel_synth -revision cnn_accel_synth
foreach P $Ps {
    puts "===== CNN accelerator, P = $P ====="
    set_parameter -name P $P
    export_assignments
    if {[catch {execute_flow -compile} msg]} { puts "COMPILE FAILED for P = $P: $msg"; continue }
    set dst ../../dse/cnn_P$P
    file mkdir $dst
    foreach ext {fit.rpt fit.summary sta.rpt map.rpt} {
        foreach src [list output_files/cnn_accel_synth.$ext cnn_accel_synth.$ext] {
            if {[file exists $src]} { file copy -force $src $dst/ }
        }
    }
}
set_parameter -name P 1
export_assignments
project_close
puts "done: reports in ecg_soc/dse/cnn_P*"
