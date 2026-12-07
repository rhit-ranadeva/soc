# Recreates the supplied Ultra96-V2 design with separate PS HP AXI interfaces.
set name Ultra96_Design
set out [file normalize $::env(PT5_HW_OUT)]
set part $::env(U96_PART)
proc register_board_repo {root} {
    if {$root eq "" || ![file isdirectory $root]} {
        return
    }
    set root [file normalize $root]
    set paths [get_param board.repoPaths]
    lappend paths $root
    if {![catch {exec find $root -name board.xml -type f} board_files]} {
        foreach board_file [split $board_files "\n"] {
            if {$board_file ne ""} {
                lappend paths [file dirname $board_file]
            }
        }
    }
    set_param board.repoPaths [lsort -unique $paths]
}

proc matching_board {boards target_part} {
    foreach board [lreverse [lsort -dictionary $boards]] {
        if {[string equal -nocase [get_property PART_NAME $board] $target_part]} {
            return $board
        }
    }
    return ""
}

if {[info exists ::env(U96_BOARD_REPO)]} {
    if {![file isdirectory $::env(U96_BOARD_REPO)]} {
        error "U96_BOARD_REPO is not a directory: $::env(U96_BOARD_REPO)"
    }
    register_board_repo $::env(U96_BOARD_REPO)
}
set store ""
# Vivado lazily loads XHub on its first invocation.
if {![catch {xhub::get_xstores xilinx_board_store} found_store] && $found_store ne ""} {
    set store $found_store
    register_board_repo [get_property LOCAL_ROOT_DIR $store]
}

set pattern {*ultra96*v2*}
if {[info exists ::env(U96_BOARD_PART)]} {
    set pattern $::env(U96_BOARD_PART)
}
set boards [get_board_parts -quiet -nocase $pattern]
set board [matching_board $boards $part]

if {$board eq "" && $store ne ""} {
    if {[catch {
        xhub::refresh_catalog $store
        set items {}
        foreach item [xhub::get_xitems] {
            if {[string match -nocase {*ultra96*v2*} $item]} {
                lappend items $item
            }
        }
        if {![llength $items]} {
            error "No Ultra96-V2 entry in the XHub catalog"
        }
        foreach item [lreverse [lsort -dictionary $items]] {
            if {[catch {xhub::install $item} install_problem]} {
                puts stderr "XHub could not install $item: $install_problem"
                continue
            }
            register_board_repo [get_property LOCAL_ROOT_DIR $store]
            set boards [get_board_parts -quiet -nocase $pattern]
            set board [matching_board $boards $part]
            if {$board ne ""} { break }
        }
    } problem]} {
        puts stderr "XHub Ultra96-V2 install failed: $problem"
    }
}
if {$board eq ""} {
    set choices {}
    foreach candidate $boards {
        lappend choices "$candidate ([get_property PART_NAME $candidate])"
    }
    error "No Ultra96-V2 board preset matching HLS part $part. Presets found: $choices. Set U96_BOARD_REPO to the board files or rebuild with the part shown by the intended preset."
}
puts "Using board preset $board for $part"
create_project gemv2k_pt5_vivado ./gemv2k_pt5_vivado -part $part
set_property board_part $board [current_project]
if {[get_property PART [current_project]] ne $part} {
    error "Board preset selected [get_property PART [current_project]], but HLS was built for $part. Use matching U96_PART and U96_BOARD_PART."
}

set accel gemv_q4_pair
if {[info exists ::env(U96_TOP)]} {
    set accel $::env(U96_TOP)
}
set project [string range $accel 5 end]
set ip_repo $project/solution1/impl/ip
if {[info exists ::env(U96_IP_REPO)]} {
    set ip_repo $::env(U96_IP_REPO)
}
set_property ip_repo_paths [list [file normalize $ip_repo]     [file normalize $::env(U96_ATTENTION_REPO)]] [current_project]
update_ip_catalog
create_bd_design $name
set ps_ip [lindex [get_ipdefs -quiet -filter {NAME == zynq_ultra_ps_e}] 0]
create_bd_cell -type ip -vlnv $ps_ip zynq_ultra_ps_e_0
set ps [get_bd_cells zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} $ps
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP1 0 CONFIG.PSU__USE__S_AXI_GP2 1 CONFIG.PSU__USE__S_AXI_GP3 1 \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH 128 CONFIG.PSU__SAXIGP3__DATA_WIDTH 128 \
    CONFIG.PSU__USE__S_AXI_GP5 1 CONFIG.PSU__SAXIGP5__DATA_WIDTH 128] $ps
set_property -dict [list CONFIG.PSU__USE__S_AXI_GP4 1 CONFIG.PSU__SAXIGP4__DATA_WIDTH 128] $ps
set wanted_mhz $::env(U96_PL_MHZ)
set pll_mhz [expr {
    [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $ps] *
    [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__DIVISOR0 $ps] *
    [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__DIVISOR1 $ps]
}]
# The board preset is in clock-override mode. Changing FREQMHZ alone
# changes the request but leaves the fabric divider at its old value.
set div0 0
for {set d1 1} {$d1 <= 63} {incr d1} {
    set d0 [expr {round($pll_mhz / ($wanted_mhz * $d1))}]
    if {$d0 >= 1 && $d0 <= 63 && abs($pll_mhz / ($d0 * $d1) - $wanted_mhz) < 0.05} {
        set div0 $d0
        break
    }
}
if {$div0 == 0} {
    error "The board preset's PL0 PLL ($pll_mhz MHz) has no integer divider for $wanted_mhz MHz."
}
set_property -dict [list CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $wanted_mhz \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__DIVISOR0 $div0 \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__DIVISOR1 $d1] $ps
set clock_hz [get_property CONFIG.FREQ_HZ [get_bd_pins $ps/pl_clk0]]
if {abs($clock_hz / 1e6 - $wanted_mhz) >= 0.05} {
    error "PS generated PL0 at $clock_hz Hz, expected $wanted_mhz MHz."
}
puts "Configured PL0 at $clock_hz Hz with dividers $div0 and $d1"

set hls [get_ipdefs -quiet -filter "NAME == $accel"]
if {[llength $hls] != 1} { error "Expected one $accel IP definition, got $hls." }
create_bd_cell -type ip -vlnv [lindex $hls 0] hls_ip_0
set ctrl [get_bd_intf_pins hls_ip_0/s_axi_control]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
    Clk_master Auto Clk_slave Auto Clk_xbar Auto \
    Master /zynq_ultra_ps_e_0/M_AXI_HPM0_FPD Slave $ctrl \
    ddr_seg Auto intc_ip {New AXI Interconnect} master_apm 0] $ctrl

set clk [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
set rst [lindex [get_bd_pins -quiet */peripheral_aresetn] 0]
if {$rst eq ""} { error "AXI control automation did not create a peripheral reset." }
set smc_ip [lindex [get_ipdefs -quiet -filter {NAME == smartconnect}] 0]
set aux_bundles {activation_ddr output0_ddr output1_ddr}
if {$accel eq "gemv_q4k_sg_pair"} {
    lappend aux_bundles pages0_ddr pages1_ddr
}
foreach {port bundles} [list 0 {weights0_ddr} 1 $aux_bundles 3 {weights1_ddr}] {
    set instance axi_smc_hp$port
    create_bd_cell -type ip -vlnv $smc_ip $instance
    set_property -dict [list CONFIG.NUM_SI [llength $bundles] CONFIG.NUM_MI 1] [get_bd_cells $instance]
    connect_bd_net $clk [get_bd_pins $instance/aclk]
    set hp_clk [get_bd_pins zynq_ultra_ps_e_0/saxihp${port}_fpd_aclk]
    if {![llength [get_bd_nets -quiet -of_objects $hp_clk]]} {
        connect_bd_net $clk $hp_clk
    }
    connect_bd_net $rst [get_bd_pins $instance/aresetn]
    set index 0
    foreach bundle $bundles {
        set input [format "S%02d_AXI" $index]
        connect_bd_intf_net [get_bd_intf_pins hls_ip_0/m_axi_$bundle] [get_bd_intf_pins $instance/$input]
        incr index
    }
    connect_bd_intf_net [get_bd_intf_pins $instance/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP${port}_FPD]
}

set attention_type [get_ipdefs -quiet -filter {NAME == gqa_decode}]
if {[llength $attention_type] != 1} { error "Expected one gqa_decode IP definition." }
create_bd_cell -type ip -vlnv [lindex $attention_type 0] gqa_ip_0
set ctrl_xbar [get_bd_cells ps8_0_axi_periph]
set_property CONFIG.NUM_MI 2 $ctrl_xbar
connect_bd_intf_net [get_bd_intf_pins $ctrl_xbar/M01_AXI] [get_bd_intf_pins gqa_ip_0/s_axi_control]
connect_bd_net $clk [get_bd_pins $ctrl_xbar/M01_ACLK] [get_bd_pins gqa_ip_0/ap_clk]
connect_bd_net $rst [get_bd_pins $ctrl_xbar/M01_ARESETN] [get_bd_pins gqa_ip_0/ap_rst_n]
assign_bd_address -offset 0xA0010000 -range 64K -target_address_space     [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] [get_bd_addr_segs gqa_ip_0/s_axi_control/Reg] -force
create_bd_cell -type ip -vlnv $smc_ip axi_smc_hp2
set_property -dict [list CONFIG.NUM_SI 4 CONFIG.NUM_MI 1] [get_bd_cells axi_smc_hp2]
connect_bd_net $clk [get_bd_pins axi_smc_hp2/aclk] [get_bd_pins $ps/saxihp2_fpd_aclk]
connect_bd_net $rst [get_bd_pins axi_smc_hp2/aresetn]
set index 0
foreach bundle {query_ddr key_ddr value_ddr result_ddr} {
    set input [format "S%02d_AXI" $index]
    connect_bd_intf_net [get_bd_intf_pins gqa_ip_0/m_axi_$bundle] [get_bd_intf_pins axi_smc_hp2/$input]
    incr index
}
connect_bd_intf_net [get_bd_intf_pins axi_smc_hp2/M00_AXI] [get_bd_intf_pins $ps/S_AXI_HP2_FPD]

set ctrl_reg [get_bd_addr_segs hls_ip_0/s_axi_control/Reg]
assign_bd_address -offset 0xA0000000 -range 64K \
    -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] $ctrl_reg -force
assign_bd_address
validate_bd_design
regenerate_bd_layout
save_bd_design
write_bd_tcl -force [file join $out Ultra96_Design_bd.tcl]

set bd_file [get_files $name.bd]
generate_target all $bd_file
add_files -norecurse [make_wrapper -files $bd_file -top]
set_property top ${name}_wrapper [current_fileset]
update_compile_order -fileset sources_1
if {$::env(U96_PL_MHZ) >= 150} {
    set_property strategy Performance_Explore [get_runs impl_1]
}
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveFanoutOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
set run [get_runs impl_1]
if {![string match "*Complete*" [get_property STATUS $run]]} {
    error "Bitstream build status: [get_property STATUS $run]"
}
open_run impl_1
report_timing_summary -file [file join $out timing_summary.rpt]
report_timing -delay_type max -max_paths 20 -input_pins -file [file join $out setup_paths.rpt]
report_timing -delay_type min -max_paths 20 -input_pins -file [file join $out hold_paths.rpt]
report_high_fanout_nets -max_nets 32 -timing -file [file join $out high_fanout.rpt]
report_clocks -file [file join $out clocks.rpt]
report_pulse_width -file [file join $out pulse_width.rpt]
report_utilization -file [file join $out utilization.rpt]
set fabric_clocks {}
set data_clock_pins [get_pins -quiet -hier -filter {REF_PIN_NAME == ap_clk && NAME =~ *hls_ip_0*}]
if {[llength $data_clock_pins]} {
    set fabric_clocks [get_clocks -quiet -of_objects $data_clock_pins]
}
if {![llength $fabric_clocks]} {
    set fabric_clocks [get_clocks -quiet clk_pl_0]
}
set requested_period [expr {1000.0 / $::env(U96_PL_MHZ)}]
set matched_clock 0
foreach fabric_clock $fabric_clocks {
    set period [get_property PERIOD $fabric_clock]
    if {abs($period - $requested_period) <= 0.025} {
        set matched_clock 1
    }
}
if {!$matched_clock} {
    error "Routed HLS accelerator clock does not match the requested period. See clocks.rpt."
}
foreach {delay_type check} {max setup min hold} {
    set worst [get_timing_paths -delay_type $delay_type -no_report_unconstrained -max_paths 1]
    if {![llength $worst] || [get_property SLACK [lindex $worst 0]] < 0} {
        error "Routed design failed the $check check. See timing_summary.rpt."
    }
}
file copy [file join [get_property DIRECTORY $run] ${name}_wrapper.bit] $out
write_hw_platform -fixed -include_bit -force -file [file join $out ${name}_wrapper.xsa]
set hwh [get_files -quiet *${name}.hwh]
if {![llength $hwh]} {
    set hwh [glob -nocomplain [file join gemv2k_pt5_vivado gemv2k_pt5_vivado.gen sources_1 bd $name hw_handoff $name.hwh]]
}
if {[llength $hwh] != 1} {error "Cannot locate one HWH handoff: $hwh"}
file copy [lindex $hwh 0] [file join $out ${name}_wrapper.hwh]
close_project
