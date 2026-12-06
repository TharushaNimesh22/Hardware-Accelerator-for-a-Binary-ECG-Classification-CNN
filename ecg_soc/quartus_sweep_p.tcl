# Step 4.4 - compile the COMPLETE SoC (ecg_soc project) for CNN_P = 1, 2, 4, 8, 16 and keep the reports.
# Run from the ecg_soc folder:
#   C:\intelFPGA_lite\22.1std\quartus\bin64\quartus_sh.exe -t quartus_sweep_p.tcl            (all P)
#   C:\intelFPGA_lite\22.1std\quartus\bin64\quartus_sh.exe -t quartus_sweep_p.tcl 4 16       (only some P)
# Reports go to ecg_soc\dse\soc_P<P>\ ; then:  python tools\collect_dse.py
# NOTE: the .sof left behind is the one of the LAST P compiled. CNN_P is reset to 1 in the .qsf at the end.
load_package flow
set Ps {1 2 4 8 16}
if {[llength $quartus(args)] > 0} { set Ps $quartus(args) }
project_open ecg_soc -revision ecg_soc
foreach P $Ps {
    puts "===== SoC, CNN_P = $P ====="
    set_parameter -name CNN_P $P
    export_assignments
    if {[catch {execute_flow -compile} msg]} { puts "COMPILE FAILED for CNN_P = $P: $msg"; continue }
    set dst dse/soc_P$P
    file mkdir $dst
    foreach ext {fit.rpt fit.summary sta.rpt map.rpt} {
        foreach src [list output_files/ecg_soc.$ext ecg_soc.$ext] {
            if {[file exists $src]} { file copy -force $src $dst/ }
        }
    }
}
set_parameter -name CNN_P 1
export_assignments
project_close
puts "done: reports in ecg_soc/dse/soc_P*"
