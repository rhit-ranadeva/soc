# Vivado 2022.2 helper for the qwen_fast block design.  Source it in the Tcl console with the
# block design OPEN:   source apply_settings.tcl
#
# It sets what is tedious to click:
#   * PL0 fabric clock (default 250 MHz = IOPLL 1500 MHz / 6 / 1)
#   * the four HP slave ports used by the accelerator (HP0..HP3, 128 bit)
#   * performance oriented synthesis / implementation strategies
# The property names are the standard ones of the ZynqMP IP but have NOT been run against your
# project: after sourcing, open the Zynq block (double click) and check PS-PL Configuration and
# Clock Configuration.  Change CLK_DIV0 for the fallback ladder:
#   6 -> 250 MHz, 7 -> 214.3 MHz, 8 -> 187.5 MHz, 10 -> 150 MHz
set CLK_DIV0 6
set PS [get_bd_cells zynq_ultra_ps_e_0]

set_property -dict [list \
  CONFIG.PSU__FPGA_PL0_ENABLE {1} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__DIVISOR0 $CLK_DIV0 \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__DIVISOR1 {1} \
] $PS

# HP0..HP3 = S_AXI_GP2..GP5 in the IP's property names
set_property -dict [list \
  CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
  CONFIG.PSU__USE__S_AXI_GP3 {1} CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
  CONFIG.PSU__USE__S_AXI_GP4 {1} CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
  CONFIG.PSU__USE__S_AXI_GP5 {1} CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
] $PS

validate_bd_design
puts "PL0 actual frequency (MHz): [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ $PS]"

# performance strategies (switch back to the defaults if implementation takes too long)
set_property strategy Flow_PerfOptimized_high [get_runs synth_1]
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
puts "Now: Generate Bitstream.  Afterwards check Reports > Timing Summary (WNS must be >= 0) and Utilization."
