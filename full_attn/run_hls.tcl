# Vitis HLS 2022.2, Vivado IP flow. Run: vitis_hls -f run_hls.tcl
cd [file dirname [file normalize [info script]]]
file mkdir build
open_project -reset build/attn_hls
set_top attn_decode
set inc "-I\"[pwd]\""
add_files attn_decode.h
add_files attn_layout.h
add_files attn_decode.cpp -cflags "-std=c++11 -DATTN_VITIS $inc"
add_files -tb test_vectors.h
add_files -tb tb_attn_decode.cpp -cflags "-std=c++11 $inc"
open_solution -reset solution1 -flow_target vivado
set part xczu3eg-sbva484-1-e
if {[info exists ::env(ATTN_PART)]} { set part $::env(ATTN_PART) }
set_part $part
set period 10
if {[info exists ::env(ATTN_PERIOD_NS)]} { set period $::env(ATTN_PERIOD_NS) }
create_clock -period $period
config_interface -m_axi_addr64
config_compile -pipeline_loops 0
csim_design
csynth_design
if {[info exists ::env(ATTN_COSIM)] && $::env(ATTN_COSIM) eq "1"} {
    cosim_design -argv "--cosim" -rtl verilog
}
export_design -format ip_catalog
set hw [glob -nocomplain build/attn_hls/solution1/impl/ip/drivers/*/src/xattn_decode_hw.h]
if {[llength $hw] != 1} { error "Cannot uniquely locate the exported xattn_decode_hw.h" }
file copy -force [lindex $hw 0] xattn_decode_hw.h
exit
