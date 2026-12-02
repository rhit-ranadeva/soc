# Vitis HLS 2022.2 flow of the attention IP (attn_q):  vitis_hls -f run_attn_hls.tcl
# Environment (optional): STEPS "csim csynth cosim export" (default: csim csynth export), CLOCK_NS (default 4),
#   UNCERT (default 15%), ATT_QH 1|2|4 (query heads per cycle; default 2), ATT_MAXCTX (default 1024)
set here [file dirname [file normalize [info script]]]
set steps "csim csynth export"
set clk 4
set unc 15%
set qh 2
set maxctx 1024
if {[info exists ::env(STEPS)]}      { set steps  $::env(STEPS) }
if {[info exists ::env(CLOCK_NS)]}   { set clk    $::env(CLOCK_NS) }
if {[info exists ::env(UNCERT)]}     { set unc    $::env(UNCERT) }
if {[info exists ::env(ATT_QH)]}     { set qh     $::env(ATT_QH) }
if {[info exists ::env(ATT_MAXCTX)]} { set maxctx $::env(ATT_MAXCTX) }

open_project -reset attn_q_proj
set_top attn_q
add_files    [file join $here attn_q.cpp] -cflags "-std=c++14 -DATT_QH=$qh -DATT_MAXCTX=$maxctx"
add_files    [file join $here attn_q.h]
add_files -tb [file join $here attn_q_tb.cpp] -cflags "-std=c++14 -DATT_QH=$qh -DATT_MAXCTX=$maxctx"
open_solution -reset solution1 -flow_target vivado
set_part {xczu3eg-sbva484-1-i}
create_clock -period $clk -name default
set_clock_uncertainty $unc
config_interface -m_axi_addr64 -m_axi_alignment_byte_size 16 -m_axi_max_widen_bitwidth 128
if {[lsearch $steps csim]   >= 0} { csim_design }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps cosim]  >= 0} { cosim_design -rtl verilog }
if {[lsearch $steps export] >= 0} { export_design -format ip_catalog -display_name "attn_q" -description "single-token attention, one layer" }
exit
