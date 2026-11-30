/*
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
