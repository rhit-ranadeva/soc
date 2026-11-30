// qwen_accel.h - whole-token Qwen2.5-0.5B (Q8_0) decode/prefill accelerator, Vitis HLS 2022.2
//
// ONE start() runs up to QW_BMAX token columns through all layers, the final norm
// and the lm_head.  The CPU only supplies the token embeddings, RoPE tables and
// the layer table through a mailbox (DDR by default, OCM optional) and reads
// back the logits.
//
// Pointers (all 128-bit beats, indices are 16-byte units relative to the pointer):
//   mem0..mem3  arena base (weights, norm/bias vectors, KV cache).  One AXI master
//               each (gmem0..gmem3), one per PS HP port.  mem0 also serves the
//               K cache reads, mem1 the V cache reads, mem2/mem3 the K/V row writes.
//   io          logits output buffer (shares AXI master gmem3 with mem3)
//   ctl         mailbox (descriptor in, status out), AXI master gmem4, see qwen_layout.h
#ifndef QWEN_ACCEL_H
#define QWEN_ACCEL_H

#include <stdint.h>
#include <ap_int.h>
#include "qwen_layout.h"

typedef ap_uint<128> beat_t;

extern "C" void qwen_accel(beat_t *mem0, beat_t *mem1, beat_t *mem2, beat_t *mem3,
                           beat_t *io, beat_t *ctl);

// m_axi depth values are used by C/RTL co-simulation only (testbench sizes its
// memories from them).  Keep in sync with the pragmas in qwen_accel.cpp.
#define QW_DEPTH_MEM  (1u << 22)   // 64 MiB of arena for the cosim testbench
#define QW_DEPTH_IO   (1u << 16)
#define QW_DEPTH_CTL  (QW_MBOX_WORDS / 4 + 16)

#endif
