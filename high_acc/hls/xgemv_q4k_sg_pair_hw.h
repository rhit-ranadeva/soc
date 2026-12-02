// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2022.2 (64-bit)
// Tool Version Limit: 2019.12
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// ==============================================================
// control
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
// 0x10 : Data signal of weights0
//        bit 31~0 - weights0[31:0] (Read/Write)
// 0x14 : Data signal of weights0
//        bit 31~0 - weights0[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of weights1
//        bit 31~0 - weights1[31:0] (Read/Write)
// 0x20 : Data signal of weights1
//        bit 31~0 - weights1[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of pages0
//        bit 31~0 - pages0[31:0] (Read/Write)
// 0x2c : Data signal of pages0
//        bit 31~0 - pages0[63:32] (Read/Write)
// 0x30 : reserved
// 0x34 : Data signal of pages1
//        bit 31~0 - pages1[31:0] (Read/Write)
// 0x38 : Data signal of pages1
//        bit 31~0 - pages1[63:32] (Read/Write)
// 0x3c : reserved
// 0x40 : Data signal of activation
//        bit 31~0 - activation[31:0] (Read/Write)
// 0x44 : Data signal of activation
//        bit 31~0 - activation[63:32] (Read/Write)
// 0x48 : reserved
// 0x4c : Data signal of output0
//        bit 31~0 - output0[31:0] (Read/Write)
// 0x50 : Data signal of output0
//        bit 31~0 - output0[63:32] (Read/Write)
// 0x54 : reserved
// 0x58 : Data signal of output1
//        bit 31~0 - output1[31:0] (Read/Write)
// 0x5c : Data signal of output1
//        bit 31~0 - output1[63:32] (Read/Write)
// 0x60 : reserved
// 0x64 : Data signal of offset0
//        bit 31~0 - offset0[31:0] (Read/Write)
// 0x68 : reserved
// 0x6c : Data signal of offset1
//        bit 31~0 - offset1[31:0] (Read/Write)
// 0x70 : reserved
// 0x74 : Data signal of blocks
//        bit 31~0 - blocks[31:0] (Read/Write)
// 0x78 : reserved
// 0x7c : Data signal of rows0
//        bit 31~0 - rows0[31:0] (Read/Write)
// 0x80 : reserved
// 0x84 : Data signal of rows1
//        bit 31~0 - rows1[31:0] (Read/Write)
// 0x88 : reserved
// 0x8c : Data signal of vectors
//        bit 31~0 - vectors[31:0] (Read/Write)
// 0x90 : reserved
// 0x94 : Data signal of status
//        bit 31~0 - status[31:0] (Read)
// 0x98 : Control signal of status
//        bit 0  - status_ap_vld (Read/COR)
//        others - reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_AP_CTRL         0x00
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_GIE             0x04
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_IER             0x08
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_ISR             0x0c
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_WEIGHTS0_DATA   0x10
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_WEIGHTS0_DATA   64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_WEIGHTS1_DATA   0x1c
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_WEIGHTS1_DATA   64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_PAGES0_DATA     0x28
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_PAGES0_DATA     64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_PAGES1_DATA     0x34
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_PAGES1_DATA     64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_ACTIVATION_DATA 0x40
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_ACTIVATION_DATA 64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_OUTPUT0_DATA    0x4c
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_OUTPUT0_DATA    64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_OUTPUT1_DATA    0x58
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_OUTPUT1_DATA    64
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_OFFSET0_DATA    0x64
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_OFFSET0_DATA    32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_OFFSET1_DATA    0x6c
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_OFFSET1_DATA    32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_BLOCKS_DATA     0x74
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_BLOCKS_DATA     32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_ROWS0_DATA      0x7c
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_ROWS0_DATA      32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_ROWS1_DATA      0x84
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_ROWS1_DATA      32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_VECTORS_DATA    0x8c
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_VECTORS_DATA    32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_STATUS_DATA     0x94
#define XGEMV_Q4K_SG_PAIR_CONTROL_BITS_STATUS_DATA     32
#define XGEMV_Q4K_SG_PAIR_CONTROL_ADDR_STATUS_CTRL     0x98

