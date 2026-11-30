#!/usr/bin/env python3
"""Install the whole-token Qwen FPGA offload into a llama.cpp tree.

    python3 apply_llama_patch.py <llama.cpp root>            # patch
    python3 apply_llama_patch.py <llama.cpp root> --revert   # restore the original files
    python3 apply_llama_patch.py <llama.cpp root> --check    # only verify the anchors

This single file carries every header it needs.  It

  1. writes qwen_hal.h, qwen_abi.h, qwen_layout.h, qwen_pack.h and
     ggml_qwen_fpga.h into ggml/src/ggml-cpu/,
  2. ggml/src/ggml-cpu/ggml-cpu.c: includes the hook and calls qw_try_graph()
     from ggml_cpu_try_fuse_ops() (graph level, replaces inp_embd..result_output)
     and qw_post_node() after each node (only used by QWEN_VALIDATE=1),
  3. ggml/src/ggml-backend.cpp: lets the CPU buffer type hand out the KV cache
     from the accelerator arena while the hint flag is set,
  4. src/llama-kv-cache.cpp: sets that flag while the KV cache is allocated,
  5. src/llama-model.cpp: skips CPU weight repacking when /dev/fpga_qwen exists
     (the accelerator needs the plain 34-byte Q8_0 block layout).

Originals are saved as <file>.pre_qwen.  Safe to run twice.  Aarch64 Linux
only; build with -DGGML_QWEN_FPGA_DISABLE to compile it out.

Do not edit the embedded headers here; edit the sources and run build_patch.py.
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

MARK = "QWEN_FPGA"
EMBEDDED = {
    'qwen_layout.h': r'''/*
 * qwen_layout.h - constants and mailbox layout shared by the HLS kernel, the
 * kernel driver, the user-space HAL and the tests.  Plain C, ASCII only.
 *
 * Model geometry is fixed to Qwen2.5-0.5B-Instruct:
 *   hidden 896 (28 Q8_0 blocks), 14 query heads, 2 KV heads, head dim 64,
 *   FFN 4864 (152 blocks), 24 layers, vocab 151936.
 */
#ifndef QWEN_LAYOUT_H
#define QWEN_LAYOUT_H

#define QW_NENG        4      /* weight-streaming engines = AXI masters gmem0..gmem3 */
#define QW_BMAX        2      /* max token columns per launch (1 or 2)               */
#define QW_D           896
#define QW_NBD         28
#define QW_FF          4864
#define QW_NBF         152
#define QW_NH          14
#define QW_NKV         2
#define QW_HD          64
#define QW_KVDIM       128    /* NKV * HD, halfs per KV cache row                    */
#define QW_QKV_ROWS    1152   /* 896 Q + 128 K + 128 V                               */
#define QW_MAXCTX      2048   /* max visible KV rows (score buffer is on chip)       */
#define QW_MAXLAYERS   32

#define QW_MAGIC       0x51574e31u   /* "QWN1" */
#define QW_ABI_VERSION 1u

/* Mailbox, in 32-bit words.  Written by the CPU, read by the IP, except STATUS. */
#define QW_W_MAGIC     0
#define QW_W_SEQ       1
#define QW_W_NTOK      2      /* valid tokens in this launch, 1..B                   */
#define QW_W_B         3      /* compute columns: 1 or 2                             */
#define QW_W_POS0      4      /* KV cell / position of token 0                       */
#define QW_W_NOUT      5      /* number of logit columns wanted, 0..B                */
#define QW_W_OUTIDX    6      /* 4 words: token column of each wanted logit          */
#define QW_W_NLAYERS   10
#define QW_W_VROWS     11     /* lm_head rows, multiple of 4 (and of 32)             */
#define QW_W_EPS       12     /* float bits, RMSNorm epsilon                         */
#define QW_W_FLAGS     13     /* bit0: copy residual x back to the X area at the end */
#define QW_W_FNORM     14     /* output_norm weight vector, 16-byte index in arena   */
#define QW_W_WLM       16     /* 4 words: lm_head engine stream bases (16B index)    */
#define QW_W_ROPE      32     /* [4][64] floats per token: cos[32], sin[32]          */
#define QW_W_X         320    /* [4][896] floats, token embeddings in / residual out */
#define QW_W_TABLE     4096   /* [QW_MAXLAYERS][QW_TAB_STRIDE] words                 */
#define QW_TAB_STRIDE  32
#define QW_W_STATUS    5120   /* word0: QW_MAGIC ok / 0xE000000n error, word1: seq   */
#define QW_MBOX_WORDS  5124
#define QW_MBOX_BYTES  (QW_MBOX_WORDS * 4)

/* per-layer table entries (word offsets inside a layer's table row) */
#define QW_T_WQKV      0      /* 4 words: engine stream bases (16B index)            */
#define QW_T_WO        4
#define QW_T_WGU       8
#define QW_T_WD        12
#define QW_T_ANW       16     /* attn_norm weight (fp32[896])                        */
#define QW_T_QKVB      17     /* fused QKV bias (fp32[1152])                         */
#define QW_T_FNW       18     /* ffn_norm weight (fp32[896])                         */
#define QW_T_KC        19     /* K cache base, fp16 [cells][128]                     */
#define QW_T_VC        20     /* V cache base, fp16 [cells][128]                     */

#define QW_ST_OK       QW_MAGIC
#define QW_ST_BADDESC  0xE0000001u

#define QW_BLK_BYTES   34     /* ggml block_q8_0 */
#define QW_GROUP_BYTES 272    /* 8 blocks: 16 B scales + 8 x 32 B quants */

#endif /* QWEN_LAYOUT_H */
''',
    'qwen_abi.h': r'''/*
 * qwen_abi.h - user space <-> kernel ABI of /dev/fpga_qwen (combined GEMV +
 * attention + whole-token accelerator driver).  Included by qwen_drv.c,
 * qwen_hal.h and qwen_test.c.
 *
 * Three buffers are exposed with mmap(fd, ..., sel * page_size):
 *   ARENA  weights (repacked), norm/bias vectors, KV cache.  Physically
 *          contiguous, non-cached (write combining).
 *   IO     logits written by the accelerator.  Cached; call QWEN_IOC_SYNC_IO
 *          after a launch before reading it (cache invalidate).
 *   MBOX   mailbox (descriptor, activations, status).  In OCM by default,
 *          otherwise a DDR buffer; non-cached either way.
 * A launch is: write the mailbox, QWEN_IOC_START, poll the status word in the
 * mailbox (no syscalls, no interrupts).  QWEN_IOC_WAIT polls ap_done in the
 * kernel and is only needed for diagnostics.
 */
#ifndef QWEN_ABI_H
#define QWEN_ABI_H

#include <linux/types.h>
#include <linux/ioctl.h>

#define QWEN_DEVICE        "/dev/fpga_qwen"
#define QWEN_DRV_VERSION   1u

#define QWEN_MMAP_ARENA    0
#define QWEN_MMAP_IO       1
#define QWEN_MMAP_MBOX     2

struct qwen_info {
	__u64 arena_size;
	__u64 io_size;
	__u64 mbox_size;
	__u32 version;
	__u32 io_cached;      /* 1: call QWEN_IOC_SYNC_IO before reading IO       */
	__u32 mbox_in_ocm;    /* 1: mailbox is OCM                                */
	__u32 reserved;
	__u64 arena_dma;      /* bus addresses programmed into the IP             */
	__u64 io_dma;
	__u64 mbox_dma;
	__u64 jobs;
};

struct qwen_regs {
	__u32 ap_ctrl, gie, ier, isr;
	__u64 mem0, mem1, mem2, mem3, io, ctl;
};

struct qwen_sync {
	__u64 offset;
	__u64 len;
};

#define QWEN_IOC_MAGIC   'Q'
#define QWEN_IOC_INFO    _IOR (QWEN_IOC_MAGIC, 1, struct qwen_info)
#define QWEN_IOC_START   _IO  (QWEN_IOC_MAGIC, 2)
#define QWEN_IOC_WAIT    _IOW (QWEN_IOC_MAGIC, 3, __u32)
#define QWEN_IOC_SYNC_IO _IOW (QWEN_IOC_MAGIC, 4, struct qwen_sync)
#define QWEN_IOC_REGS    _IOR (QWEN_IOC_MAGIC, 5, struct qwen_regs)

#endif /* QWEN_ABI_H */
''',
    'qwen_pack.h': r'''/*
 * qwen_pack.h - host-side repacking of ggml Q8_0 weights into the engine
 * stream format.  Plain C (also valid C++).  Used by the HAL, the board test
 * and the HLS testbench, so all three agree with the hardware.
 *
 * ggml block_q8_0: 34 bytes = fp16 d, int8 qs[32].
 *
 * A matrix is split over the QW_NENG engines by row: global row r goes to engine
 * r % QW_NENG as that engine's local row r / QW_NENG.  Each engine reads ONE linear
 * stream, so its rows are stored back to back.  The stream is a sequence of
 * 272-byte groups, 8 blocks per group, blocks running across row boundaries:
 *     beat 0        : 8 x fp16 scales (block m at bytes 2m, 2m+1)
 *     beat 1+2m     : qs[0..15]  of block m
 *     beat 2+2m     : qs[16..31] of block m
 * The last group is zero padded.  Total bytes equal the original 34 B/block.
 *
 * Fused FFN matrix ("gate/up"): engine e handles unit u = QW_NENG*j+e and stores
 * two rows per unit, gate row u then up row u.
 */
#ifndef QWEN_PACK_H
#define QWEN_PACK_H

#include <stdint.h>
#include <string.h>
#include "qwen_layout.h"

/* virtual matrix made of up to 3 contiguous ggml row blocks (used for Q|K|V) */
typedef struct {
	const uint8_t *p[3];
	uint32_t       n[3];   /* rows in each segment */
	uint64_t       rb;     /* row bytes = nb * 34  */
} qw_vmat;

static inline const uint8_t *qw_vrow(const qw_vmat *m, uint32_t r)
{
	int s = 0;
	while (s < 2 && r >= m->n[s]) {
		r -= m->n[s];
		++s;
	}
	return m->p[s] + (uint64_t)r * m->rb;
}

static inline uint64_t qw_engine_bytes(uint32_t nrows, uint32_t nb)
{
	uint64_t nblk = (uint64_t)nrows * nb;
	return ((nblk + 7) / 8) * QW_GROUP_BYTES;
}

/*
 * Pack the stream of engine e.  nrows = rows of THIS engine (for gate/up that
 * is 2 x units).  If bm != NULL the matrix is gate (am) / up (bm).
 */
static inline void qw_pack_engine(uint8_t *out, const qw_vmat *am, const qw_vmat *bm,
				  uint32_t e, uint32_t nrows, uint32_t nb)
{
	const uint64_t nblk = (uint64_t)nrows * nb;
	const uint64_t ng = (nblk + 7) / 8;
	uint32_t i = 0, jb = 0;
	const uint8_t *rp = NULL;
	uint8_t g[QW_GROUP_BYTES];
	uint64_t gi;
	int m;

#define QW_ROWPTR(li) (bm ? qw_vrow(((li) & 1) ? bm : am, QW_NENG * ((li) >> 1) + e) \
			  : qw_vrow(am, QW_NENG * (li) + e))
	if (nrows)
		rp = QW_ROWPTR(0);
	for (gi = 0; gi < ng; ++gi) {
		memset(g, 0, sizeof(g));
		for (m = 0; m < 8; ++m) {
			if (i >= nrows)
				break;
			{
				const uint8_t *src = rp + (uint64_t)jb * QW_BLK_BYTES;
				g[2 * m] = src[0];
				g[2 * m + 1] = src[1];
				memcpy(g + 16 + 32 * m, src + 2, 32);
			}
			if (++jb == nb) {
				jb = 0;
				++i;
				rp = (i < nrows) ? QW_ROWPTR(i) : NULL;
			}
		}
		memcpy(out + gi * QW_GROUP_BYTES, g, QW_GROUP_BYTES);
	}
#undef QW_ROWPTR
}

#endif /* QWEN_PACK_H */
''',
    'qwen_hal.h': r'''/*
 * qwen_hal.h - user-space HAL for the whole-token Qwen accelerator
 * (/dev/fpga_qwen).  Header only, C, no ggml dependency: used by llama.cpp
 * (ggml-cpu.c) and by qwen_test.c.
 *
 * Environment variables:
 *   QWEN_FPGA=0       disable the accelerator
 *   QWEN_KV_MB=N      arena space reserved for the KV cache (default 96)
 *   QWEN_TRACE=1      print per-launch timing
 *   QWEN_TIMEOUT_S=N  launch timeout in seconds (default 60)
 */
#ifndef QWEN_HAL_H
#define QWEN_HAL_H

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "qwen_abi.h"
#include "qwen_layout.h"
#include "qwen_pack.h"

struct qw_hal {
	int fd, ready, poisoned, trace;
	struct qwen_info info;
	uint8_t *arena, *io;
	volatile uint32_t *mbox;
	uint64_t wused;          /* bump pointer of the weight area, bytes     */
	uint64_t kv_off, kv_cap, kv_used;
	double timeout_s;
	unsigned long long launches;
	double t_wait;
};

static struct qw_hal qw = { .fd = -1 };

static inline double qw_now(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void qw_dsb(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dsb sy" ::: "memory");
#else
	__sync_synchronize();
#endif
}

static int qw_hal_open(void)
{
	const char *s;
	long page = sysconf(_SC_PAGESIZE);
	void *m;

	if (qw.ready || qw.fd >= 0)
		return qw.ready ? 0 : -1;
	if ((s = getenv("QWEN_FPGA")) && !strcmp(s, "0"))
		return -1;
	qw.trace = (s = getenv("QWEN_TRACE")) && strcmp(s, "0");
	qw.timeout_s = (s = getenv("QWEN_TIMEOUT_S")) && atof(s) > 0 ? atof(s) : 60.0;
	qw.fd = open(QWEN_DEVICE, O_RDWR | O_CLOEXEC);
	if (qw.fd < 0) {
		fprintf(stderr, "qwen fpga: cannot open %s: %s\n", QWEN_DEVICE, strerror(errno));
		return -1;
	}
	if (ioctl(qw.fd, QWEN_IOC_INFO, &qw.info) < 0) {
		fprintf(stderr, "qwen fpga: INFO failed: %s\n", strerror(errno));
		return -1;
	}
	m = mmap(NULL, qw.info.arena_size, PROT_READ | PROT_WRITE, MAP_SHARED, qw.fd,
		 (off_t)QWEN_MMAP_ARENA * page);
	if (m == MAP_FAILED) goto fail;
	qw.arena = (uint8_t *)m;
	m = mmap(NULL, qw.info.io_size, PROT_READ | PROT_WRITE, MAP_SHARED, qw.fd, (off_t)QWEN_MMAP_IO * page);
	if (m == MAP_FAILED) goto fail;
	qw.io = (uint8_t *)m;
	m = mmap(NULL, qw.info.mbox_size, PROT_READ | PROT_WRITE, MAP_SHARED, qw.fd, (off_t)QWEN_MMAP_MBOX * page);
	if (m == MAP_FAILED) goto fail;
	qw.mbox = (volatile uint32_t *)m;

	{
		uint64_t kv = (uint64_t)((s = getenv("QWEN_KV_MB")) && atoi(s) > 0 ? atoi(s) : 96) << 20;

		if (kv > qw.info.arena_size / 2)
			kv = qw.info.arena_size / 2;
		qw.kv_cap = kv & ~4095ull;
		qw.kv_off = (qw.info.arena_size - qw.kv_cap) & ~4095ull;
		qw.wused = 4096;      /* keep index 0 unused */
	}
	memset((void *)(uintptr_t)qw.mbox, 0, QW_MBOX_BYTES);
	qw.ready = 1;
	fprintf(stderr, "qwen fpga: arena %.0f MiB (KV %.0f MiB), mailbox in %s, io %s\n",
		(double)qw.info.arena_size / (1 << 20), (double)qw.kv_cap / (1 << 20),
		qw.info.mbox_in_ocm ? "OCM" : "DDR", qw.info.io_cached ? "cached" : "coherent");
	return 0;
fail:
	fprintf(stderr, "qwen fpga: mmap failed: %s\n", strerror(errno));
	return -1;
}

/* ---------------------------------------------------------------- arena */
static inline uint32_t qw_index(const void *p)
{
	return (uint32_t)(((const uint8_t *)p - qw.arena) >> 4);
}

static inline int qw_in_arena(const void *p, size_t bytes)
{
	return qw.ready && (const uint8_t *)p >= qw.arena &&
	       (const uint8_t *)p + bytes <= qw.arena + qw.info.arena_size;
}

/* weights, norm and bias vectors */
static uint8_t *qw_alloc_w(uint64_t bytes)
{
	uint64_t off = (qw.wused + 4095) & ~4095ull;

	if (!qw.ready || off + bytes > qw.kv_off)
		return NULL;
	qw.wused = off + bytes;
	return qw.arena + off;
}

/* KV cache memory handed to ggml; NULL if it does not fit */
static void *qw_alloc_kv(uint64_t bytes)
{
	uint64_t off = (qw.kv_used + 4095) & ~4095ull;

	if (!qw.ready || off + bytes > qw.kv_cap)
		return NULL;
	qw.kv_used = off + bytes;
	return qw.arena + qw.kv_off + off;
}

static int qw_place_matrix(const qw_vmat *a, const qw_vmat *b, uint32_t rows_per_eng, uint32_t nb,
			   uint32_t base[4])
{
	uint32_t e;

	base[0] = base[1] = base[2] = base[3] = 0;
	for (e = 0; e < QW_NENG; ++e) {
		uint8_t *p = qw_alloc_w(qw_engine_bytes(rows_per_eng, nb));

		if (!p)
			return -1;
		qw_pack_engine(p, a, b, e, rows_per_eng, nb);
		base[e] = qw_index(p);
	}
	return 0;
}

static int qw_place_f32(const float *v, size_t n, uint32_t *idx)
{
	uint8_t *p = qw_alloc_w(n * 4);

	if (!p)
		return -1;
	memcpy(p, v, n * 4);
	*idx = qw_index(p);
	return 0;
}

/* --------------------------------------------------------------- mailbox */
static void qw_set_table(const uint32_t *tab, uint32_t nlayers)
{
	memcpy((void *)(uintptr_t)(qw.mbox + QW_W_TABLE), tab, (size_t)nlayers * QW_TAB_STRIDE * 4);
}

struct qw_job {
	uint32_t ntok, B, pos0, nout, outidx[4];
	uint32_t nlayers, vrows, flags, fnorm, wlm[4];
	float eps;
	const float *x;      /* [ntok][896] embeddings                    */
	const float *rope;   /* [ntok][64] cos[32] sin[32]                */
};

static int qw_start_and_wait(void)
{
	double t0 = qw_now();
	uint32_t st;

	qw_dsb();
	if (ioctl(qw.fd, QWEN_IOC_START) < 0) {
		fprintf(stderr, "qwen fpga: START failed: %s\n", strerror(errno));
		return -1;
	}
	for (;;) {
		unsigned i;

		for (i = 0; i < 4096; ++i) {
			st = qw.mbox[QW_W_STATUS];
			if (st)
				goto done;
		}
		if (qw_now() - t0 > qw.timeout_s) {
			__u32 one = 1;

			fprintf(stderr, "qwen fpga: launch timed out after %.0f s\n", qw.timeout_s);
			ioctl(qw.fd, QWEN_IOC_WAIT, &one);
			return -1;
		}
	}
done:
	qw.t_wait += qw_now() - t0;
	if (st != QW_ST_OK) {
		fprintf(stderr, "qwen fpga: IP reported status 0x%08x\n", st);
		return -1;
	}
	return 0;
}

/* Run one launch.  Logits (if nout > 0) are then readable with qw_logits(). */
static int qw_launch(const struct qw_job *j)
{
	uint32_t i, hdr[QW_W_X];
	float zero[QW_BMAX * QW_D];

	if (!qw.ready || qw.poisoned)
		return -1;
	memset(hdr, 0, sizeof(hdr));
	hdr[QW_W_MAGIC] = QW_MAGIC;
	hdr[QW_W_SEQ] = (uint32_t)++qw.launches;
	hdr[QW_W_NTOK] = j->ntok;
	hdr[QW_W_B] = j->B;
	hdr[QW_W_POS0] = j->pos0;
	hdr[QW_W_NOUT] = j->nout;
	for (i = 0; i < 4; ++i) {
		hdr[QW_W_OUTIDX + i] = j->outidx[i];
		hdr[QW_W_WLM + i] = j->wlm[i];
	}
	hdr[QW_W_NLAYERS] = j->nlayers;
	hdr[QW_W_VROWS] = j->vrows;
	memcpy(&hdr[QW_W_EPS], &j->eps, 4);
	hdr[QW_W_FLAGS] = j->flags;
	hdr[QW_W_FNORM] = j->fnorm;

	/* rope[] and x[] are written first, the header (with the magic) last */
	memset(zero, 0, sizeof(zero));
	memcpy((void *)(uintptr_t)(qw.mbox + QW_W_ROPE), zero, QW_BMAX * 64 * 4);
	memcpy((void *)(uintptr_t)(qw.mbox + QW_W_ROPE), j->rope, (size_t)j->ntok * 64 * 4);
	memcpy((void *)(uintptr_t)(qw.mbox + QW_W_X), zero, (size_t)QW_BMAX * QW_D * 4);
	memcpy((void *)(uintptr_t)(qw.mbox + QW_W_X), j->x, (size_t)j->ntok * QW_D * 4);
	qw.mbox[QW_W_STATUS] = 0;
	qw.mbox[QW_W_STATUS + 1] = 0;
	memcpy((void *)(uintptr_t)qw.mbox, hdr, QW_W_ROPE * 4);

	if (qw_start_and_wait() < 0) {
		qw.poisoned = 1;
		return -1;
	}
	if (j->nout && qw.info.io_cached) {
		struct qwen_sync s;
		unsigned bo = j->nout > 1 ? 2 : 1;

		s.offset = 0;
		s.len = (uint64_t)bo * j->vrows * 4;
		if (ioctl(qw.fd, QWEN_IOC_SYNC_IO, &s) < 0) {
			fprintf(stderr, "qwen fpga: SYNC_IO failed: %s\n", strerror(errno));
			qw.poisoned = 1;
			return -1;
		}
	}
	return 0;
}

static inline const float *qw_logits(unsigned col, uint32_t vrows)
{
	return (const float *)(qw.io + (size_t)col * vrows * 4);
}

/* residual stream after the last layer (only valid if QW flag bit0 was set) */
static inline const float *qw_xdump(unsigned col)
{
	return (const float *)(uintptr_t)(qw.mbox + QW_W_X + (size_t)col * QW_D);
}

#endif /* QWEN_HAL_H */
''',
    'ggml_qwen_fpga.h': r'''/*
 * ggml_qwen_fpga.h - whole-token FPGA offload for Qwen2.5-0.5B Q8_0 decode and prefill.
 * Included by ggml-cpu.c (static functions, one translation unit).
 *
 * qw_try_graph() is called from ggml_cpu_try_fuse_ops() for every node.  When
 * the node is the first RMS_NORM of the model (its input is the "embd" tensor), the
 * hook scans the graph up to "result_output", checks that it is the plain
 * Qwen2 decode graph with a contiguous single-sequence KV cache, runs all the
 * tokens on the accelerator in chunks of up to 2 and writes the logits into
 * the result tensor.  The skipped nodes are never executed.  Any doubt means
 * the hook returns 0 and ggml computes the graph on the CPU as usual.
 *
 * Environment: QWEN_FPGA=0 off, QWEN_VALIDATE=1 compare against the CPU
 * result (the CPU graph then runs as well), QWEN_TRACE=1 timing per graph.
 */
#ifndef GGML_QWEN_FPGA_H
#define GGML_QWEN_FPGA_H

#include <math.h>
#include "qwen_hal.h"

extern void * (*ggml_qwen_kv_alloc_hook)(size_t size);

struct qw_layer_t {
	const struct ggml_tensor *q, *k, *v, *o, *gate, *up, *down;
	const struct ggml_tensor *anw, *fnw, *bq, *bk, *bv;
	const struct ggml_tensor *kc, *vc;
};

struct qw_plan_t {
	int first, last, L;
	uint32_t V, N, nout;
	float eps, freq_base;
	const struct ggml_tensor *embd, *pos, *kidx, *vidx, *mask, *rows, *outids, *result, *onorm, *lm;
	struct qw_layer_t l[QW_MAXLAYERS];
};

static struct {
	int state;                 /* 0 = not tried, 1 = active, -1 = disabled */
	int uploaded, validate, trace;
	const void *wptr[QW_MAXLAYERS][7];
	const void *lmptr;
	uint32_t tab[QW_MAXLAYERS][QW_TAB_STRIDE];
	uint32_t kptr[QW_MAXLAYERS], vptr[QW_MAXLAYERS];
	uint32_t wlm[4], fnorm;
	volatile int decision;
	/* validation state */
	float *val_logits;
	const struct ggml_tensor *val_node;
	uint32_t val_n;
	unsigned long long graphs, fallbacks, tokens, val_bad, val_ok;
	double t_hw, t_total;
} qwg;

static int qw_why_line;
static const char *qw_why_node = "";

static void qw_tdesc(const char *label, const struct ggml_tensor *t)
{
	if (!t) {
		fprintf(stderr, "    %-8s (null)\n", label);
		return;
	}
	fprintf(stderr, "    %-8s '%s' type=%d ne=[%lld %lld %lld %lld] nb=[%zu %zu %zu] extra=%p data=%p\n", label, t->name,
		(int)t->type, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], t->nb[0],
		t->nb[1], t->nb[2], (void *)t->extra, (void *)t->data);
}

static void qw_dump(int line, const struct qw_plan_t *p)
{
	static int last = -1;

	if (!qwg.trace || line == last)
		return;
	last = line;
	fprintf(stderr, "qwen fpga: plan rejected at line %d: L=%d N=%u V=%u nout=%u eps=%g freq_base=%g arena=[%p +%llu]\n",
		line, p->L, p->N, p->V, p->nout, p->eps, p->freq_base, (void *)qw.arena,
		(unsigned long long)(qw.ready ? qw.info.arena_size : 0));
	qw_tdesc("embd", p->embd);
	qw_tdesc("pos", p->pos);
	qw_tdesc("kidx", p->kidx);
	qw_tdesc("vidx", p->vidx);
	qw_tdesc("mask", p->mask);
	qw_tdesc("rows", p->rows);
	qw_tdesc("outids", p->outids);
	qw_tdesc("result", p->result);
	qw_tdesc("lm", p->lm);
	qw_tdesc("onorm", p->onorm);
	qw_tdesc("L0.q", p->l[0].q);
	qw_tdesc("L0.down", p->l[0].down);
	qw_tdesc("L0.bq", p->l[0].bq);
	qw_tdesc("L0.kc", p->l[0].kc);
	qw_tdesc("L0.vc", p->l[0].vc);
}

#define QW_NO() do { qw_why_line = __LINE__; qw_dump(__LINE__, p); return 0; } while (0)

static int qw_blk_name(const char *name, int *il, const char **suffix)
{
	char *e;
	long v;

	if (strncmp(name, "blk.", 4))
		return 0;
	v = strtol(name + 4, &e, 10);
	if (e == name + 4 || *e != '.' || v < 0 || v >= QW_MAXLAYERS)
		return 0;
	*il = (int)v;
	*suffix = e + 1;
	return 1;
}

static void qw_describe(const char *what, const struct ggml_tensor *t)
{
	static int shown;

	if (!qwg.trace || shown >= 6)
		return;
	shown++;
	if (!t) {
		fprintf(stderr, "qwen fpga: %s tensor is missing\n", what);
		return;
	}
	fprintf(stderr, "qwen fpga: %s '%s' type=%d ne=[%lld %lld %lld %lld] nb=[%zu %zu] extra=%p data=%p\n", what,
		t->name, (int)t->type, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
		(long long)t->ne[3], t->nb[0], t->nb[1], (void *)t->extra, (void *)t->data);
}

static int qw_q8_ok(const struct ggml_tensor *t, int64_t ne0, int64_t ne1)
{
	const int ok = t && t->type == GGML_TYPE_Q8_0 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 &&
		       t->ne[3] == 1 && t->nb[1] == (size_t)(ne0 / 32) * 34 && t->extra == NULL && t->data;

	if (!ok)
		qw_describe("rejected Q8_0 weight", t);
	return ok;
}

static int qw_f32_ok(const struct ggml_tensor *t, int64_t n)
{
	const int ok = t && t->type == GGML_TYPE_F32 && t->ne[0] == n && t->ne[1] == 1 && t->nb[0] == 4 && t->data;

	if (!ok)
		qw_describe("rejected F32 vector", t);
	return ok;
}

/* classify a weight tensor of a layer and remember it */
static void qw_note_weight(struct qw_plan_t *p, const struct ggml_tensor *s)
{
	int il;
	const char *sfx;

	if (!s || !s->name[0])
		return;
	if (!strcmp(s->name, "output_norm.weight")) {
		p->onorm = s;
		return;
	}
	if (!qw_blk_name(s->name, &il, &sfx))
		return;
	if (!strcmp(sfx, "attn_q.weight")) p->l[il].q = s;
	else if (!strcmp(sfx, "attn_k.weight")) p->l[il].k = s;
	else if (!strcmp(sfx, "attn_v.weight")) p->l[il].v = s;
	else if (!strcmp(sfx, "attn_output.weight")) p->l[il].o = s;
	else if (!strcmp(sfx, "ffn_gate.weight")) p->l[il].gate = s;
	else if (!strcmp(sfx, "ffn_up.weight")) p->l[il].up = s;
	else if (!strcmp(sfx, "ffn_down.weight")) p->l[il].down = s;
	else if (!strcmp(sfx, "attn_norm.weight")) p->l[il].anw = s;
	else if (!strcmp(sfx, "ffn_norm.weight")) p->l[il].fnw = s;
	else if (!strcmp(sfx, "attn_q.bias")) p->l[il].bq = s;
	else if (!strcmp(sfx, "attn_k.bias")) p->l[il].bk = s;
	else if (!strcmp(sfx, "attn_v.bias")) p->l[il].bv = s;
}

/* row index tensors of set_rows are I64 (older trees: I32) */
static int qw_idx_ok(const struct ggml_tensor *t, uint32_t n)
{
	return t && (t->type == GGML_TYPE_I64 || t->type == GGML_TYPE_I32) && t->ne[0] >= (int64_t)n && t->data;
}

static inline int64_t qw_idx_at(const struct ggml_tensor *t, uint32_t i)
{
	return t->type == GGML_TYPE_I64 ? ((const int64_t *)t->data)[i] : (int64_t)((const int32_t *)t->data)[i];
}

/* Walk the graph from the first RMS_NORM to "result_output".  Returns 1 if it is exactly the supported graph. */
static int qw_scan(const struct ggml_cgraph *g, int n0, struct qw_plan_t *p)
{
	int i, fa = 0, l;

	memset(p, 0, sizeof(*p));
	p->first = n0;
	p->last = -1;
	p->embd = g->nodes[n0]->src[0];
	for (i = n0; i < g->n_nodes; ++i) {
		const struct ggml_tensor *n = g->nodes[i];
		int k;

		if (ggml_op_is_empty(n->op))
			continue;
		switch (n->op) {
		case GGML_OP_RMS_NORM:
			if (i == n0) memcpy(&p->eps, n->op_params, 4);
			break;
		case GGML_OP_MUL:
			qw_note_weight(p, n->src[0]);
			qw_note_weight(p, n->src[1]);
			break;
		case GGML_OP_ADD:
			qw_note_weight(p, n->src[1]);
			break;
		case GGML_OP_MUL_MAT:
			qw_note_weight(p, n->src[0]);
			if (!strcmp(n->name, "result_output")) {
				p->result = n;
				p->lm = n->src[0];
				p->last = i;
				goto scanned;
			}
			break;
		case GGML_OP_ROPE: {
			int32_t mode = n->op_params[2], nd = n->op_params[1];
			float fb, fs, ef, af;

			memcpy(&fb, (const int32_t *)n->op_params + 5, 4);
			memcpy(&fs, (const int32_t *)n->op_params + 6, 4);
			memcpy(&ef, (const int32_t *)n->op_params + 7, 4);
			memcpy(&af, (const int32_t *)n->op_params + 8, 4);
			if (mode != 2 || nd != 64 || fs != 1.0f || ef != 0.0f || af != 1.0f || n->src[2])
				QW_NO();
			if (p->freq_base != 0.0f && p->freq_base != fb)
				QW_NO();
			p->freq_base = fb;
			if (!p->pos) p->pos = n->src[1];
			else if (p->pos != n->src[1]) QW_NO();
			break;
		}
		case GGML_OP_SET_ROWS:
			/* ggml_set_rows(): src[0] = values, src[1] = row indices, src[2] = destination */
			if (!p->kidx) p->kidx = n->src[1];
			else if (!p->vidx) p->vidx = n->src[1];
			break;
		case GGML_OP_FLASH_ATTN_EXT: {
			float sc, mb, sf;

			if (fa >= QW_MAXLAYERS)
				QW_NO();
			memcpy(&sc, n->op_params, 4);
			memcpy(&mb, (const int32_t *)n->op_params + 1, 4);
			memcpy(&sf, (const int32_t *)n->op_params + 2, 4);
			if (sc != 0.125f || mb != 0.0f || sf != 0.0f)
				QW_NO();
			/* src[4] sinks, src[6]/src[7] bias must be absent; src[5] is the kv_rows list (flash_attn_ext_rows) */
			for (k = 4; k < GGML_MAX_SRC; ++k)
				if (k != 5 && n->src[k])
					QW_NO();
			if (fa == 0) p->rows = n->src[5];
			else if (p->rows != n->src[5]) QW_NO();
			p->l[fa].kc = n->src[1];
			p->l[fa].vc = n->src[2];
			if (!p->mask) p->mask = n->src[3];
			else if (p->mask != n->src[3]) QW_NO();
			++fa;
			break;
		}
		case GGML_OP_GET_ROWS:
			if (i > n0) {
				if (p->outids && p->outids != n->src[1]) QW_NO();
				p->outids = n->src[1];
			}
			break;
		case GGML_OP_GLU:
		case GGML_OP_UNARY:
			break;
		default:
			qw_why_node = n->name;
			QW_NO();
		}
	}
	QW_NO();
scanned:
	p->L = fa;
	if (fa < 1 || !p->pos || !p->kidx || !p->mask || !p->result || !p->onorm || !p->lm)
		QW_NO();
	if (!p->embd || p->embd->type != GGML_TYPE_F32 || p->embd->ne[0] != QW_D || p->embd->nb[1] != QW_D * 4 ||
	    p->embd->ne[2] != 1 || p->embd->ne[3] != 1)
		QW_NO();
	p->N = (uint32_t)p->embd->ne[1];
	p->V = (uint32_t)p->lm->ne[1];
	if (!qw_q8_ok(p->lm, QW_D, p->lm->ne[1]) || (p->V & 3) || p->V < 32 || p->V > 262144)
		QW_NO();
	if (!qw_f32_ok(p->onorm, QW_D) || p->eps <= 0.0f || p->freq_base <= 0.0f)
		QW_NO();
	if (p->result->type != GGML_TYPE_F32 || p->result->ne[0] != p->V || p->result->nb[1] != (size_t)p->V * 4)
		QW_NO();
	p->nout = (uint32_t)p->result->ne[1];
	if (p->nout < 1 || p->nout > p->N)
		QW_NO();
	if (p->pos->type != GGML_TYPE_I32 || p->pos->ne[0] < (int64_t)p->N || !p->pos->data)
		QW_NO();
	if (!qw_idx_ok(p->kidx, p->N))
		QW_NO();
	if (p->vidx && !qw_idx_ok(p->vidx, p->N))
		QW_NO();
	if (p->mask->type != GGML_TYPE_F16 || p->mask->ne[1] < (int64_t)p->N || p->mask->ne[2] != 1 ||
	    p->mask->ne[3] != 1 || p->mask->nb[0] != 2 || !p->mask->data)
		QW_NO();
	if (p->rows && (p->rows->type != GGML_TYPE_I32 || p->rows->ne[0] != p->mask->ne[0] || p->rows->ne[1] != 1 ||
			!p->rows->data))
		QW_NO();
	if (p->nout < p->N && (!p->outids || p->outids->type != GGML_TYPE_I32 || p->outids->ne[0] != p->nout ||
			       !p->outids->data))
		QW_NO();
	for (l = 0; l < p->L; ++l) {
		const struct qw_layer_t *w = &p->l[l];
		const struct ggml_tensor *kv[2] = { w->kc, w->vc };

		if (!qw_q8_ok(w->q, QW_D, 896) || !qw_q8_ok(w->k, QW_D, 128) || !qw_q8_ok(w->v, QW_D, 128) ||
		    !qw_q8_ok(w->o, QW_D, QW_D) || !qw_q8_ok(w->gate, QW_D, QW_FF) || !qw_q8_ok(w->up, QW_D, QW_FF) ||
		    !qw_q8_ok(w->down, QW_FF, QW_D))
			QW_NO();
		if (!qw_f32_ok(w->anw, QW_D) || !qw_f32_ok(w->fnw, QW_D) || !qw_f32_ok(w->bq, 896) ||
		    !qw_f32_ok(w->bk, 128) || !qw_f32_ok(w->bv, 128))
			QW_NO();
		for (i = 0; i < 2; ++i) {
			const struct ggml_tensor *t = kv[i];

			if (!t || t->type != GGML_TYPE_F16 || t->ne[0] != 64 || t->ne[2] != 2 || t->ne[3] != 1 ||
			    t->nb[0] != 2 || t->nb[1] != 256 || t->nb[2] != 128 || !t->data)
				QW_NO();
			if (!qw_in_arena(t->data, (size_t)256 * (size_t)t->ne[1]))
				QW_NO();
		}
	}
	return 1;
}

static void qw_rope_cs(int pos, float freq_base, float *cs)
{
	const float theta_scale = powf(freq_base, -2.0f / 64.0f);
	float theta = (float)pos;
	int i;

	for (i = 0; i < 32; ++i) {
		cs[i] = cosf(theta);
		cs[32 + i] = sinf(theta);
		theta *= theta_scale;
	}
}

/* copy all weights into the arena in the engine stream format (once per process) */
static int qw_upload(const struct qw_plan_t *p)
{
	int l;
	double t0 = qw_now();
	uint32_t base[4];
	qw_vmat a, b;

	for (l = 0; l < p->L; ++l) {
		const struct qw_layer_t *w = &p->l[l];
		uint32_t *t = qwg.tab[l];
		float qb[1152];
		qw_vmat qkv;

		memset(t, 0, QW_TAB_STRIDE * 4);
		qkv.p[0] = w->q->data; qkv.p[1] = w->k->data; qkv.p[2] = w->v->data;
		qkv.n[0] = 896; qkv.n[1] = 128; qkv.n[2] = 128; qkv.rb = QW_NBD * 34;
		if (qw_place_matrix(&qkv, NULL, QW_QKV_ROWS / QW_NENG, QW_NBD, base)) return -1;
		memcpy(&t[QW_T_WQKV], base, 16);
		a.p[0] = w->o->data; a.p[1] = a.p[2] = NULL; a.n[0] = QW_D; a.n[1] = a.n[2] = 0; a.rb = QW_NBD * 34;
		if (qw_place_matrix(&a, NULL, QW_D / QW_NENG, QW_NBD, base)) return -1;
		memcpy(&t[QW_T_WO], base, 16);
		a.p[0] = w->gate->data; a.n[0] = QW_FF;
		b = a;
		b.p[0] = w->up->data;
		if (qw_place_matrix(&a, &b, 2 * (QW_FF / QW_NENG), QW_NBD, base)) return -1;
		memcpy(&t[QW_T_WGU], base, 16);
		a.p[0] = w->down->data; a.n[0] = QW_D; a.rb = QW_NBF * 34;
		if (qw_place_matrix(&a, NULL, QW_D / QW_NENG, QW_NBF, base)) return -1;
		memcpy(&t[QW_T_WD], base, 16);
		if (qw_place_f32((const float *)w->anw->data, QW_D, &t[QW_T_ANW])) return -1;
		if (qw_place_f32((const float *)w->fnw->data, QW_D, &t[QW_T_FNW])) return -1;
		memcpy(qb, w->bq->data, 896 * 4);
		memcpy(qb + 896, w->bk->data, 128 * 4);
		memcpy(qb + 1024, w->bv->data, 128 * 4);
		if (qw_place_f32(qb, 1152, &t[QW_T_QKVB])) return -1;
		qwg.wptr[l][0] = w->q->data; qwg.wptr[l][1] = w->k->data; qwg.wptr[l][2] = w->v->data;
		qwg.wptr[l][3] = w->o->data; qwg.wptr[l][4] = w->gate->data; qwg.wptr[l][5] = w->up->data;
		qwg.wptr[l][6] = w->down->data;
	}
	a.p[0] = p->lm->data; a.p[1] = a.p[2] = NULL; a.n[0] = p->V; a.n[1] = a.n[2] = 0; a.rb = QW_NBD * 34;
	if (qw_place_matrix(&a, NULL, p->V / QW_NENG, QW_NBD, qwg.wlm)) return -1;
	if (qw_place_f32((const float *)p->onorm->data, QW_D, &qwg.fnorm)) return -1;
	qwg.lmptr = p->lm->data;
	fprintf(stderr, "qwen fpga: %d layers + lm_head uploaded in %.2f s, %.0f MiB of arena used\n", p->L,
		qw_now() - t0, (double)qw.wused / (1 << 20));
	return 0;
}

static int qw_same_weights(const struct qw_plan_t *p)
{
	int l;

	if (p->lm->data != qwg.lmptr)
		return 0;
	for (l = 0; l < p->L; ++l)
		if (qwg.wptr[l][0] != p->l[l].q->data || qwg.wptr[l][6] != p->l[l].down->data)
			return 0;
	return 1;
}

/* check that this is a plain causal single-sequence batch with cell index == position */
static int qw_check_inputs(const struct qw_plan_t *p, int *pos0)
{
	static uint8_t seen[QW_MAXCTX];
	const int32_t *pos = (const int32_t *)p->pos->data;
	const int32_t *rows = p->rows ? (const int32_t *)p->rows->data : NULL;
	const int64_t ncol = p->mask->ne[0];
	uint32_t t, c;

	if (pos[0] < 0 || (uint64_t)pos[0] + p->N > QW_MAXCTX)
		QW_NO();
	if (!rows && ncol < (int64_t)pos[0] + (int64_t)p->N)
		QW_NO();
	for (t = 0; t < p->N; ++t) {
		const uint16_t *row = (const uint16_t *)((const char *)p->mask->data + t * p->mask->nb[1]);
		const uint32_t pt = (uint32_t)pos[0] + t;

		if (pos[t] != pos[0] + (int32_t)t || qw_idx_at(p->kidx, t) != (int64_t)pos[t] ||
		    (p->vidx && qw_idx_at(p->vidx, t) != (int64_t)pos[t]))
			QW_NO();
		if (rows) {
			/* mask column c refers to cache cell rows[c]; the visible cells must be exactly 0..pt once each */
			uint32_t vis = 0;

			memset(seen, 0, pt + 1);
			for (c = 0; c < (uint32_t)ncol; ++c) {
				if (row[c] == 0 || row[c] == 0x8000) {
					const int32_t cell = rows[c];

					if (cell < 0 || (uint32_t)cell > pt || seen[cell])
						QW_NO();
					seen[cell] = 1;
					++vis;
				} else if (row[c] != 0xFC00) {
					QW_NO();
				}
			}
			if (vis != pt + 1)
				QW_NO();
		} else {
			for (c = 0; c <= pt; ++c)
				if (row[c] != 0 && row[c] != 0x8000)
					QW_NO();
			for (c = pt + 1; c < (uint32_t)ncol; ++c)
				if (row[c] != 0xFC00)
					QW_NO();
		}
	}
	*pos0 = pos[0];
	return 1;
}

static int qw_run(const struct qw_plan_t *p, int pos0)
{
	uint32_t s, k;
	const int32_t *outs = (const int32_t *)(p->outids ? p->outids->data : NULL);
	float *dst0 = qwg.val_logits ? qwg.val_logits : (float *)p->result->data;
	double t0;

	for (s = 0; s < p->N; s += QW_BMAX) {
		struct qw_job j;
		float rope[QW_BMAX * 64];
		uint32_t ntok = p->N - s < QW_BMAX ? p->N - s : QW_BMAX, t, jo = 0, gk[QW_BMAX];

		memset(&j, 0, sizeof(j));
		for (t = 0; t < ntok; ++t)
			qw_rope_cs(pos0 + (int)(s + t), p->freq_base, rope + t * 64);
		for (k = 0; k < p->nout; ++k) {
			const uint32_t tok = outs ? (uint32_t)outs[k] : k;

			if (tok >= s && tok < s + ntok) {
				j.outidx[jo] = tok - s;
				gk[jo++] = k;
			}
		}
		j.ntok = ntok;
		j.B = ntok == 1 ? 1 : 2;
		j.pos0 = (uint32_t)pos0 + s;
		j.nout = jo;
		j.nlayers = (uint32_t)p->L;
		j.vrows = p->V;
		j.eps = p->eps;
		j.fnorm = qwg.fnorm;
		memcpy(j.wlm, qwg.wlm, 16);
		j.x = (const float *)((const char *)p->embd->data + (size_t)s * QW_D * 4);
		j.rope = rope;
		t0 = qw_now();
		if (qw_launch(&j))
			return -1;
		qwg.t_hw += qw_now() - t0;
		for (t = 0; t < jo; ++t)
			memcpy(dst0 + (size_t)gk[t] * p->V, qw_logits(t, p->V), (size_t)p->V * 4);
	}
	return 0;
}

static void qw_report(void)
{
	if (qwg.graphs || qwg.fallbacks)
		fprintf(stderr, "qwen fpga: graphs=%llu tokens=%llu fallbacks=%llu hw+copy=%.2fs total=%.2fs",
			qwg.graphs, qwg.tokens, qwg.fallbacks, qwg.t_hw, qwg.t_total);
	if (qwg.validate)
		fprintf(stderr, " validate: ok=%llu bad=%llu", qwg.val_ok, qwg.val_bad);
	if (qwg.graphs || qwg.fallbacks)
		fprintf(stderr, "\n");
}

static void *qw_kv_alloc_wrap(size_t size)
{
	void *p = qw_alloc_kv(size);

	if (!p)
		fprintf(stderr, "qwen fpga: KV cache of %.1f MiB does not fit in the %.0f MiB KV area "
			"(QWEN_KV_MB), the CPU path will be used\n", (double)size / (1 << 20), (double)qw.kv_cap / (1 << 20));
	return p;
}

static void qw_init_once(void)
{
	const char *s;

	qwg.state = -1;
	if (qw_hal_open())
		return;
	qwg.validate = (s = getenv("QWEN_VALIDATE")) && strcmp(s, "0");
	qwg.trace = qw.trace;
	qwg.state = 1;
	ggml_qwen_kv_alloc_hook = qw_kv_alloc_wrap;
	atexit(qw_report);
}

/* open the device when the library loads so that the KV cache can be placed in the arena */
__attribute__((constructor)) static void qw_ctor(void)
{
	if (qwg.state == 0)
		qw_init_once();
}

/* Called for every node.  Returns the number of nodes to skip after this one, or 0. */
static int qw_try_graph(const struct ggml_cgraph *cgraph, int node_n, const struct ggml_compute_params *params)
{
	const struct ggml_tensor *node = cgraph->nodes[node_n];

	if (qwg.state < 0 || node->op != GGML_OP_RMS_NORM || !node->src[0])
		return 0;
	/* the embeddings tensor is named "embd" by build_inp_embd() (older trees: "inp_embd") */
	if (strcmp(node->src[0]->name, "embd") && strncmp(node->src[0]->name, "inp_embd", 8)) {
		static int shown;

		if (qwg.trace && params->ith == 0 && shown < 4) {
			shown++;
			fprintf(stderr, "qwen fpga: rms_norm input '%s' is not the embeddings tensor, skipped\n", node->src[0]->name);
		}
		return 0;
	}

	if (params->ith == 0) {
		static struct qw_plan_t plan;
		int pos0 = 0, ok = 0;
		double t0 = qw_now();

		qwg.decision = 0;
		if (qwg.state == 0)
			qw_init_once();
		if (qwg.state > 0 && qw_scan(cgraph, node_n, &plan) && qw_check_inputs(&plan, &pos0)) {
			ok = 1;
			if (!qwg.uploaded) {
				if (qw_upload(&plan)) {
					fprintf(stderr, "qwen fpga: arena too small for the model, offload disabled\n");
					qwg.state = -1;
					ok = 0;
				} else {
					qwg.uploaded = 1;
				}
			} else if (!qw_same_weights(&plan)) {
				fprintf(stderr, "qwen fpga: model weights changed, offload disabled\n");
				qwg.state = -1;
				ok = 0;
			}
		}
		if (ok) {
			int l, changed = 0;

			for (l = 0; l < plan.L; ++l) {
				uint32_t kc = qw_index(plan.l[l].kc->data), vc = qw_index(plan.l[l].vc->data);

				if (qwg.kptr[l] != kc || qwg.vptr[l] != vc || qwg.tab[l][QW_T_KC] != kc) {
					qwg.kptr[l] = kc;
					qwg.vptr[l] = vc;
					qwg.tab[l][QW_T_KC] = kc;
					qwg.tab[l][QW_T_VC] = vc;
					changed = 1;
				}
			}
			if (changed || qwg.graphs == 0)
				qw_set_table(&qwg.tab[0][0], (uint32_t)plan.L);
			if (qwg.validate) {
				free(qwg.val_logits);
				qwg.val_logits = (float *)malloc((size_t)plan.nout * plan.V * 4);
				qwg.val_node = plan.result;
				qwg.val_n = plan.nout * plan.V;
			}
			if (qw_run(&plan, pos0) == 0) {
				qwg.graphs++;
				qwg.tokens += plan.N;
				qwg.decision = qwg.validate ? 0 : plan.last - node_n;
			} else {
				fprintf(stderr, "qwen fpga: launch failed, CPU takes over\n");
				qwg.fallbacks++;
				qwg.state = -1;
				free(qwg.val_logits);
				qwg.val_logits = NULL;
				qwg.val_node = NULL;
			}
		} else if (qwg.state > 0) {
			static int last_line = -1;

			qwg.fallbacks++;
			if (qw_why_line != last_line) {
				last_line = qw_why_line;
				fprintf(stderr, "qwen fpga: graph not offloaded (check at ggml_qwen_fpga.h:%d, node '%s'), CPU path\n",
					qw_why_line, qw_why_node);
			}
		}
		qwg.t_total += qw_now() - t0;
		if (qwg.trace && qwg.decision)
			fprintf(stderr, "qwen fpga: graph of %u token(s) in %.1f ms\n", plan.N, (qw_now() - t0) * 1e3);
	}
	ggml_barrier(params->threadpool);
	return qwg.decision;
}

/* validation: after the CPU finished "result_output", compare with the FPGA logits */
static void qw_post_node(const struct ggml_compute_params *params, const struct ggml_tensor *node)
{
	if (!qwg.val_node || node != qwg.val_node || params->ith != 0)
		return;
	{
		const float *cpu = (const float *)node->data;
		const uint32_t n = qwg.val_n;
		double mx = 0, mref = 0;
		uint32_t i, a_cpu = 0, a_hw = 0, V = (uint32_t)node->ne[0];

		for (i = 0; i < n; ++i) {
			double d = fabs((double)cpu[i] - (double)qwg.val_logits[i]);

			if (d > mx) mx = d;
			if (fabs((double)cpu[i]) > mref) mref = fabs((double)cpu[i]);
			if (i < V) {
				if (cpu[i] > cpu[a_cpu]) a_cpu = i;
				if (qwg.val_logits[i] > qwg.val_logits[a_hw]) a_hw = i;
			}
		}
		if (mx <= 0.05 * mref && a_cpu == a_hw) {
			qwg.val_ok++;
		} else {
			qwg.val_bad++;
			fprintf(stderr, "qwen fpga VALIDATE MISMATCH: max_abs=%.4g (max|cpu|=%.4g) argmax cpu=%u hw=%u\n", mx,
				mref, a_cpu, a_hw);
		}
		if (qwg.trace)
			fprintf(stderr, "qwen fpga validate: max_abs=%.4g max|cpu|=%.4g argmax %u/%u\n", mx, mref, a_cpu, a_hw);
	}
	qwg.val_node = NULL;
}

#endif /* GGML_QWEN_FPGA_H */
''',
}

CPU_DIR = Path("ggml/src/ggml-cpu")
CPU_C = CPU_DIR / "ggml-cpu.c"
BACKEND = Path("ggml/src/ggml-backend.cpp")
KVCACHE = Path("src/llama-kv-cache.cpp")
MODEL = Path("src/llama-model.cpp")

INCLUDE_C = """// BEGIN QWEN_FPGA
#if !defined(GGML_QWEN_FPGA_DISABLE) && defined(__linux__) && defined(__aarch64__)
#define GGML_QWEN_FPGA 1
#include "ggml_qwen_fpga.h"
#endif
// END QWEN_FPGA
"""

FUSE_HOOK = """    // BEGIN QWEN_FPGA
#ifdef GGML_QWEN_FPGA
    {
        const int qwen_skip = qw_try_graph(cgraph, node_n, params);
        if (qwen_skip > 0) {
            return qwen_skip;
        }
    }
#endif
    // END QWEN_FPGA
"""

POST_HOOK = """            // BEGIN QWEN_FPGA
#ifdef GGML_QWEN_FPGA
            qw_post_node(&params, node);
#endif
            // END QWEN_FPGA
"""

BACKEND_DEF = """// BEGIN QWEN_FPGA
extern "C" {
__attribute__((visibility("default"))) void * (*ggml_qwen_kv_alloc_hook)(size_t size) = NULL;
__attribute__((visibility("default"))) int ggml_qwen_kv_hint = 0;
}
// END QWEN_FPGA

"""

BACKEND_USE = """    // BEGIN QWEN_FPGA
    if (ggml_qwen_kv_hint && ggml_qwen_kv_alloc_hook) {
        void * qwen_data = ggml_qwen_kv_alloc_hook(size);
        if (qwen_data) {
            return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_from_ptr_i, qwen_data, size);
        }
    }
    // END QWEN_FPGA
"""

KV_DECL = """// BEGIN QWEN_FPGA
extern "C" { extern int ggml_qwen_kv_hint; }
// END QWEN_FPGA
"""


MODEL_USE = r"""    // BEGIN QWEN_FPGA
    // the accelerator needs the plain Q8_0 layout: no CPU weight repacking when it is present
    bool qwen_plain_weights = false;
#if defined(__linux__) && defined(__aarch64__) && !defined(GGML_QWEN_FPGA_DISABLE)
    {
        const char * qwen_env = getenv("QWEN_FPGA");
        qwen_plain_weights = access("/dev/fpga_qwen", F_OK) == 0 && !(qwen_env != nullptr && strcmp(qwen_env, "0") == 0);
        if (qwen_plain_weights) {
            LLAMA_LOG_INFO("%s: /dev/fpga_qwen present, CPU weight repacking is disabled\n", __func__);
        }
    }
#endif
    // END QWEN_FPGA
"""

MODEL_INC = """// BEGIN QWEN_FPGA
#if defined(__linux__)
#include <unistd.h>
#endif
#include <cstdlib>
#include <cstring>
// END QWEN_FPGA
"""


def die(msg):
    sys.exit("apply_llama_patch: " + msg)


def read(path):
    raw = path.read_bytes()
    return raw.decode("utf-8").replace("\r\n", "\n"), b"\r\n" in raw


def write(path, text, crlf):
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def backup(path):
    b = path.with_name(path.name + ".pre_qwen")
    if not b.exists():
        shutil.copyfile(path, b)


def patch_cpu_c(text):
    # 1. include after the last top-level quoted/system include in the first 80 lines
    lines = text.split("\n")
    last, depth = -1, 0
    for i, l in enumerate(lines[:80]):
        s = l.strip()
        if re.match(r"#\s*(if|ifdef|ifndef)\b", s):
            depth += 1
        elif re.match(r"#\s*endif\b", s):
            depth -= 1
        elif depth == 0 and re.match(r"#\s*include\b", s):
            last = i
    if last < 0:
        die("no #include found near the top of ggml-cpu.c")
    lines[last + 1:last + 1] = INCLUDE_C.rstrip("\n").split("\n")
    text = "\n".join(lines)

    # 2. graph hook at the top of ggml_cpu_try_fuse_ops (after the node is read)
    m = re.search(r"^static int ggml_cpu_try_fuse_ops\(", text, re.M)
    if not m:
        die("ggml_cpu_try_fuse_ops() not found: this llama.cpp version has no fusion hook")
    anchor = "    struct ggml_tensor * node = cgraph->nodes[node_n];\n"
    pos = text.find(anchor, m.start())
    if pos < 0 or pos - m.start() > 1500:
        die("anchor 'struct ggml_tensor * node = cgraph->nodes[node_n];' not found in ggml_cpu_try_fuse_ops")
    pos += len(anchor)
    text = text[:pos] + "\n" + FUSE_HOOK + text[pos:]

    # 3. post-node hook in ggml_graph_compute_thread
    m = re.search(r"^static thread_ret_t ggml_graph_compute_thread\(", text, re.M)
    if not m:
        die("ggml_graph_compute_thread() not found")
    anchor = "            ggml_compute_forward(&params, node);\n"
    pos = text.find(anchor, m.start())
    if pos < 0 or pos - m.start() > 3000:
        die("anchor 'ggml_compute_forward(&params, node);' not found in ggml_graph_compute_thread")
    pos += len(anchor)
    return text[:pos] + POST_HOOK + text[pos:]


def patch_backend(text):
    m = re.search(r"^static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer\([^)]*\) \{\n", text, re.M)
    if not m:
        die("ggml_backend_cpu_buffer_type_alloc_buffer() not found in ggml-backend.cpp")
    if "ggml_backend_cpu_buffer_from_ptr_i" not in text[:m.start()]:
        die("ggml_backend_cpu_buffer_from_ptr_i is not defined before the CPU alloc function")
    text = text[:m.end()] + BACKEND_USE + text[m.end():]
    return text[:m.start()] + BACKEND_DEF + text[m.start():]


def patch_kv(text):
    anchor = re.search(r"^    for \(auto & \[buft, ctx\] : ctx_map\) \{\n        ggml_backend_buffer_t buf = ctxs_bufs\.emplace\(", text, re.M)
    if not anchor:
        die("KV cache allocation loop not found in llama-kv-cache.cpp")
    end = text.find("\n    }\n", anchor.end())
    if end < 0:
        die("end of the KV cache allocation loop not found")
    end += len("\n    }\n")
    text = text[:end] + "    ggml_qwen_kv_hint = 0;\n" + text[end:]
    text = text[:anchor.start()] + "    ggml_qwen_kv_hint = 1;\n" + text[anchor.start():]
    lines = text.split("\n")
    last = max(i for i, l in enumerate(lines[:60]) if l.startswith("#include"))
    lines[last + 1:last + 1] = ["", *KV_DECL.rstrip("\n").split("\n")]
    return "\n".join(lines)


def patch_model(text):
    old = "    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);\n"
    if text.count(old) != 1:
        die("make_cpu_buft_list(devices, params.use_extra_bufts, ...) call not found once in llama-model.cpp")
    new = "    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts && !qwen_plain_weights, params.no_host);\n"
    text = text.replace(old, MODEL_USE + new)
    lines = text.split("\n")
    last = max(i for i, l in enumerate(lines[:80]) if l.startswith("#include"))
    lines[last + 1:last + 1] = ["", *MODEL_INC.rstrip("\n").split("\n")]
    return "\n".join(lines)


def run(root, revert, check):
    targets = [(root / CPU_C, patch_cpu_c), (root / BACKEND, patch_backend), (root / KVCACHE, patch_kv), (root / MODEL, patch_model)]
    for path, _ in targets:
        if not path.is_file():
            die("missing " + str(path))
    if revert:
        for path, _ in targets:
            b = path.with_name(path.name + ".pre_qwen")
            if b.exists():
                shutil.copyfile(b, path)
                print("restored", path)
        for name in EMBEDDED:
            if (root / CPU_DIR / name).exists():
                (root / CPU_DIR / name).unlink()
        print("removed the embedded headers")
        return
    todo = []
    for path, fn in targets:
        text, crlf = read(path)
        if MARK in text:
            print("already patched:", path)
            continue
        todo.append((path, fn(text), crlf))   # dies here if an anchor is missing
    if check:
        print("all anchors found; nothing written")
        return
    for path, new, crlf in todo:
        backup(path)
        write(path, new, crlf)
        print("patched", path)
    for name, content in EMBEDDED.items():
        with open(str(root / CPU_DIR / name), "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
    print("wrote", ", ".join(EMBEDDED), "->", root / CPU_DIR)
    print("done. Rebuild with your aarch64 toolchain; run with QWEN_TRACE=1 to see the hook working.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="llama.cpp source root")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    run(a.root.resolve(), a.revert, a.check)
