// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2022.2 (64-bit)
// Tool Version Limit: 2019.12
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// ==============================================================
// CTRL
// 0x00 : Control signals
//        bit 0  - ap_start (Read/Write/COH)
//        bit 1  - ap_done (Read/COR)
//        bit 2  - ap_idle (Read)
//        bit 3  - ap_ready (Read/COR)
//        bit 7  - auto_restart (Read/Write)
//        bit 9  - interrupt (Read)
//        others - reserved
// 0x04 : Global Interrupt Enable Register
//        bit 0  - Global Interrupt Enable (Read/Write)
//        others - reserved
// 0x08 : IP Interrupt Enable Register (Read/Write)
//        bit 0 - enable ap_done interrupt (Read/Write)
//        bit 1 - enable ap_ready interrupt (Read/Write)
//        others - reserved
// 0x0c : IP Interrupt Status Register (Read/TOW)
//        bit 0 - ap_done (Read/TOW)
//        bit 1 - ap_ready (Read/TOW)
//        others - reserved
// 0x10 : Data signal of mem0
//        bit 31~0 - mem0[31:0] (Read/Write)
// 0x14 : Data signal of mem0
//        bit 31~0 - mem0[63:32] (Read/Write)
// 0x18 : reserved
// 0x20 : Data signal of mem1
//        bit 31~0 - mem1[31:0] (Read/Write)
// 0x24 : Data signal of mem1
//        bit 31~0 - mem1[63:32] (Read/Write)
// 0x28 : reserved
// 0x30 : Data signal of mem2
//        bit 31~0 - mem2[31:0] (Read/Write)
// 0x34 : Data signal of mem2
//        bit 31~0 - mem2[63:32] (Read/Write)
// 0x38 : reserved
// 0x40 : Data signal of mem3
//        bit 31~0 - mem3[31:0] (Read/Write)
// 0x44 : Data signal of mem3
//        bit 31~0 - mem3[63:32] (Read/Write)
// 0x48 : reserved
// 0x50 : Data signal of io
//        bit 31~0 - io[31:0] (Read/Write)
// 0x54 : Data signal of io
//        bit 31~0 - io[63:32] (Read/Write)
// 0x58 : reserved
// 0x60 : Data signal of ctl
//        bit 31~0 - ctl[31:0] (Read/Write)
// 0x64 : Data signal of ctl
//        bit 31~0 - ctl[63:32] (Read/Write)
// 0x68 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XQWEN_ACCEL_CTRL_ADDR_AP_CTRL   0x00
#define XQWEN_ACCEL_CTRL_ADDR_GIE       0x04
#define XQWEN_ACCEL_CTRL_ADDR_IER       0x08
#define XQWEN_ACCEL_CTRL_ADDR_ISR       0x0c
#define XQWEN_ACCEL_CTRL_ADDR_MEM0_DATA 0x10
#define XQWEN_ACCEL_CTRL_BITS_MEM0_DATA 64
#define XQWEN_ACCEL_CTRL_ADDR_MEM1_DATA 0x20
#define XQWEN_ACCEL_CTRL_BITS_MEM1_DATA 64
#define XQWEN_ACCEL_CTRL_ADDR_MEM2_DATA 0x30
#define XQWEN_ACCEL_CTRL_BITS_MEM2_DATA 64
#define XQWEN_ACCEL_CTRL_ADDR_MEM3_DATA 0x40
#define XQWEN_ACCEL_CTRL_BITS_MEM3_DATA 64
#define XQWEN_ACCEL_CTRL_ADDR_IO_DATA   0x50
#define XQWEN_ACCEL_CTRL_BITS_IO_DATA   64
#define XQWEN_ACCEL_CTRL_ADDR_CTL_DATA  0x60
#define XQWEN_ACCEL_CTRL_BITS_CTL_DATA  64

