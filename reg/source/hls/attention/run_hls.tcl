set here [file dirname [file normalize [info script]]]
open_project -reset gqa_decode
set_top gqa_decode
add_files [file join $here gqa_decode.cpp]
add_files -tb [file join $here gqa_decode_tb.cpp]
open_solution -reset solution1 -flow_target vivado
set_part {xczu3eg-sbva484-1-i}
create_clock -period 4.000 -name default
csim_design
csynth_design
cosim_design -trace_level none
exit
