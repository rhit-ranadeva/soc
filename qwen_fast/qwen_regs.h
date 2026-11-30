/*
 * qwen_regs.h - AXI-Lite register map of qwen_accel.
 * If the HLS generated header xqwen_accel_hw.h (from
 * qwen_proj/solution1/impl/ip/drivers/qwen_accel_v1_0/src/) is next to this
 * file, its offsets are used (the tool is the source of truth).  Otherwise the
 * offsets requested by the pragmas in qwen_accel.cpp are used.
 */
#ifndef QWEN_REGS_H
#define QWEN_REGS_H

#if defined(__has_include)
#  if __has_include("xqwen_accel_hw.h")
#    include "xqwen_accel_hw.h"
#    define QWEN_REGS_FROM_HLS 1
#  endif
#endif

#ifdef QWEN_REGS_FROM_HLS
#  define QWEN_R_AP_CTRL XQWEN_ACCEL_CTRL_ADDR_AP_CTRL
#  define QWEN_R_GIE     XQWEN_ACCEL_CTRL_ADDR_GIE
#  define QWEN_R_IER     XQWEN_ACCEL_CTRL_ADDR_IER
#  define QWEN_R_ISR     XQWEN_ACCEL_CTRL_ADDR_ISR
#  define QWEN_R_MEM0    XQWEN_ACCEL_CTRL_ADDR_MEM0_DATA   /* 64-bit: lo, hi at +4 */
#  define QWEN_R_MEM1    XQWEN_ACCEL_CTRL_ADDR_MEM1_DATA
#  ifndef XQWEN_ACCEL_CTRL_ADDR_MEM3_DATA
#    error "xqwen_accel_hw.h is from an older kernel (no mem2/mem3): copy the one exported by THIS qwen_fast project"
#  endif
#  define QWEN_R_MEM2    XQWEN_ACCEL_CTRL_ADDR_MEM2_DATA
#  define QWEN_R_MEM3    XQWEN_ACCEL_CTRL_ADDR_MEM3_DATA
#  define QWEN_R_IO      XQWEN_ACCEL_CTRL_ADDR_IO_DATA
#  define QWEN_R_CTL     XQWEN_ACCEL_CTRL_ADDR_CTL_DATA
#  define QWEN_REGS_SRC  "xqwen_accel_hw.h (HLS generated)"
#else
#  define QWEN_R_AP_CTRL 0x00
#  define QWEN_R_GIE     0x04
#  define QWEN_R_IER     0x08
#  define QWEN_R_ISR     0x0c
#  define QWEN_R_MEM0    0x10
#  define QWEN_R_MEM1    0x20
#  define QWEN_R_MEM2    0x30
#  define QWEN_R_MEM3    0x40
#  define QWEN_R_IO      0x50
#  define QWEN_R_CTL     0x60
#  define QWEN_REGS_SRC  "requested defaults (no generated header found)"
#endif

#define QWEN_CTRL_START  (1u << 0)
#define QWEN_CTRL_DONE   (1u << 1)   /* clear-on-read */
#define QWEN_CTRL_IDLE   (1u << 2)
#define QWEN_IRQ_MASK    3u
#define QWEN_MIN_REG_BYTES 0x100

#endif /* QWEN_REGS_H */
