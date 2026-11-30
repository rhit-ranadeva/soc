# Vitis HLS 2022.2 flow for the whole-token Qwen accelerator.
#
#   vitis_hls -f run_hls.tcl
#
# Environment overrides (all optional):
#   STEPS     subset of "csim csynth cosim export"   (default: csim csynth export)
#   CLOCK_NS  clock period in ns                     (default 4 = 250 MHz)
#   UNCERT    clock uncertainty                      (default 12%)
#   PART      FPGA part                              (default xczu3eg-sbva484-1-e, Ultra96-V2)
#   LAYERS    layers in the testbench model          (default 2; cosim always runs 1 decode)
#
# C simulation runs the full testbench (4 launches).  Co-simulation runs only
# the single launch guarded by __RTL_SIMULATION__ and is slow (one layer of
# weights, millions of cycles); start with csim + csynth.

set here  [file dirname [file normalize [info script]]]
set steps "csim csynth export"
set clk   4
set unc   12%
set part  xczu3eg-sbva484-1-e
set layers 2
if {[info exists ::env(STEPS)]}    { set steps  $::env(STEPS) }
if {[info exists ::env(CLOCK_NS)]} { set clk    $::env(CLOCK_NS) }
if {[info exists ::env(UNCERT)]}   { set unc    $::env(UNCERT) }
if {[info exists ::env(PART)]}     { set part   $::env(PART) }
if {[info exists ::env(LAYERS)]}   { set layers $::env(LAYERS) }

open_project -reset qwen_proj
set_top qwen_accel
add_files    [file join $here qwen_accel.cpp] -cflags "-std=c++14"
add_files    [file join $here qwen_accel.h]
add_files    [file join $here qwen_layout.h]
add_files -tb [file join $here tb_qwen_accel.cpp] -cflags "-std=c++14 -DQW_TB_LAYERS=$layers"
add_files -tb [file join $here qwen_pack.h]
add_files -tb [file join $here qwen_ref.h]

open_solution -reset solution1
set_part $part
create_clock -period $clk -name default
set_clock_uncertainty $unc
config_interface -m_axi_addr64 -m_axi_alignment_byte_size 16 -m_axi_max_widen_bitwidth 128

if {[lsearch $steps csim]   >= 0} { csim_design }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps cosim]  >= 0} { cosim_design -rtl verilog }
if {[lsearch $steps export] >= 0} {
    export_design -format ip_catalog -rtl verilog -display_name "qwen_accel" -description "Whole-token Qwen2.5-0.5B Q8_0 accelerator"
}
exit
