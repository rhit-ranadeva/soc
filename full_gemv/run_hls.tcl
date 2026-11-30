# Vitis HLS 2022.2 flow for the Q8_0 GEMV accelerator.
#
#   cd llama-fpga-accelerator-opt/hls/src
#   vitis_hls -f run_hls.tcl                        ;# csim + csynth + cosim + export
#
# Environment overrides (all optional):
#   STEPS      subset of "csim csynth cosim export"   e.g.  STEPS="csim"  or  STEPS="csim csynth"
#   CLOCK_NS   clock period in ns            (default 8   = 125 MHz; try 6.67 / 5 once timing slack is known)
#   PART       FPGA part                     (default xczu3eg-sbva484-1-e, the Ultra96-V2)
#
# C simulation runs the FULL testbench; co-simulation automatically runs only
# the short list of cases guarded by __RTL_SIMULATION__ in tb_gemv_q8_0.cpp.

set here  [file dirname [file normalize [info script]]]
set steps "csim csynth cosim export"
set clk   8
set part  xczu3eg-sbva484-1-e
if {[info exists ::env(STEPS)]}    { set steps $::env(STEPS) }
if {[info exists ::env(CLOCK_NS)]} { set clk   $::env(CLOCK_NS) }
if {[info exists ::env(PART)]}     { set part  $::env(PART) }

open_project -reset clk_proj_opt
set_top gemv_q8_0_accel
add_files    [file join $here gemv_q8_0.cpp]
add_files    [file join $here gemv_q8_0.h]
add_files -tb [file join $here tb_gemv_q8_0.cpp]

open_solution -reset solution1
set_part $part
create_clock -period $clk -name default

if {[lsearch $steps csim]    >= 0} { csim_design }
if {[lsearch $steps csynth]  >= 0} { csynth_design }
if {[lsearch $steps cosim]   >= 0} { cosim_design -rtl verilog }
if {[lsearch $steps export]  >= 0} { export_design -format ip_catalog -rtl verilog -display_name "gemv_q8_0_accel" }
exit

