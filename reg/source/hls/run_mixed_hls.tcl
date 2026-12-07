set here [file dirname [file normalize [info script]]]
open_project -reset q4k_sg_pair
set_top gemv_q4k_sg_pair
add_files [file join $here gemv_q4k_pair.cpp] -cflags "-DQ4K_PREFETCH_PAGE_ADDRESSES"
add_files -tb [file join $here gemv_mixed_tb.cpp] -cflags "-DQ4K_PAGED_TEST -I$here"
open_solution -reset solution1 -flow_target vivado
set_part {xczu3eg-sbva484-1-i}
create_clock -period 4.000 -name default
csim_design
csynth_design
cosim_design -trace_level none
export_design -format ip_catalog
exit
