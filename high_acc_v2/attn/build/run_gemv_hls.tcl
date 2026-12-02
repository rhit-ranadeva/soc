# Vitis HLS 2022.2: builds the GEMV IP (gemv_q4k_sg_pair, scatter-gather pair of Q4_K engines) from
# <high_acc_v2>/hls/gemv_q4k_pair.cpp.  Same settings as her hls/run_q4k_sg_hls.tcl (page-table prefetch on,
# 5 ns clock target, part xczu3eg-sbva484-1-i), but the steps are selectable because cosim is very slow.
#
#   vitis_hls -f run_gemv_hls.tcl            (run it in an empty work directory: it creates ./q4k_sg_pair/)
#
# Environment (all optional):
#   STEPS        "csim csynth cosim export"   default "csim csynth export"
#   CLOCK_NS     clock period target in ns    default 5.000 (the design is implemented at 4.0 ns = 250 MHz)
#   Q4K_PREFETCH 1 = prefetch the page table (default 1, what her submitted build used), 0 = off
#
# Result: ./q4k_sg_pair/solution1/impl/ip   (the IP repository Vivado needs), report in ./q4k_sg_pair/solution1/syn/report/
set here [file dirname [file normalize [info script]]]
set src  [file normalize [file join $here .. .. hls]]
set steps "csim csynth export"
set clk   5.000
set pref  1
if {[info exists ::env(STEPS)]}        { set steps $::env(STEPS) }
if {[info exists ::env(CLOCK_NS)]}     { set clk   $::env(CLOCK_NS) }
if {[info exists ::env(Q4K_PREFETCH)]} { set pref  $::env(Q4K_PREFETCH) }

open_project -reset q4k_sg_pair
set_top gemv_q4k_sg_pair
if {$pref eq "1"} {
    add_files [file join $src gemv_q4k_pair.cpp] -cflags "-DQ4K_PREFETCH_PAGE_ADDRESSES"
} else {
    add_files [file join $src gemv_q4k_pair.cpp]
}
add_files [file join $src gemv_q4k_pair.h]
add_files -tb [file join $src gemv_q4k_pair_tb.cpp] -cflags "-DQ4K_PAGED_TEST"
open_solution -reset solution1 -flow_target vivado
set_part {xczu3eg-sbva484-1-i}
create_clock -period $clk -name default
if {[lsearch $steps csim]   >= 0} { csim_design }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps cosim]  >= 0} { cosim_design -trace_level none }
if {[lsearch $steps export] >= 0} { export_design -format ip_catalog }
exit
