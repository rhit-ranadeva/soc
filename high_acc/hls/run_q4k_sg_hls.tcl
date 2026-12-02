set here [file dirname [file normalize [info script]]]
open_project -reset q4k_sg_pair
set_top gemv_q4k_sg_pair
if {[info exists ::env(Q4K_PREFETCH)] && $::env(Q4K_PREFETCH) eq "1"} {
    add_files [file join $here gemv_q4k_pair.cpp] -cflags "-DQ4K_PREFETCH_PAGE_ADDRESSES"
} else {
    add_files [file join $here gemv_q4k_pair.cpp]
}
add_files -tb [file join $here gemv_q4k_pair_tb.cpp] -cflags "-DQ4K_PAGED_TEST"
open_solution -reset solution1 -flow_target vivado
set_part {xczu3eg-sbva484-1-i}
create_clock -period 5.000 -name default
csim_design
csynth_design
cosim_design -trace_level none
export_design -format ip_catalog
exit
