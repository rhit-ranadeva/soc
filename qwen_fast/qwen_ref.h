/*
 * qwen_ref.h - plain C float reference of the whole-token datapath that the
 * accelerator implements.  Same math as the HLS kernel (Q8_0 activations,
 * fp16 KV cache, two-pass softmax), different summation order.  Used by the
 * HLS testbench and by the board test.
 */
#ifndef QWEN_REF_H
#define QWEN_REF_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qwen_layout.h"

static inline uint32_t qw_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float qw_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* IEEE half -> float, exact including subnormals */
static inline float qw_h2f(uint16_t h)
{
	uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u, bits;
	if (e == 0) {
		if (m == 0) {
			bits = sign;
		} else {
			int ex = 113;
			while (!(m & 1024u)) { m <<= 1; --ex; }
			bits = sign | ((uint32_t)ex << 23) | ((m & 1023u) << 13);
		}
	} else if (e == 31) {
		bits = sign | 0x7f800000u | (m << 13);
	} else {
		bits = sign | ((e + 112u) << 23) | (m << 13);
	}
	return qw_u2f(bits);
}

/* float -> IEEE half, round to nearest even */
static inline uint16_t qw_f2h(float f)
{
	uint32_t u = qw_f2u(f), sign = (u >> 16) & 0x8000u, exp = (u >> 23) & 0xffu, man = u & 0x7fffffu;
	int32_t ex;
	uint32_t h, rem;

	if (exp == 255)
		return (uint16_t)(sign | 0x7c00u | (man ? (0x200u | (man >> 13)) : 0u));
	ex = (int32_t)exp - 127 + 15;
	if (ex >= 31)
		return (uint16_t)(sign | 0x7c00u);
	if (ex <= 0) {
		uint32_t shift, half;
		if (ex < -10)
			return (uint16_t)sign;
		man |= 0x800000u;
		shift = (uint32_t)(14 - ex);
		h = man >> shift;
		rem = man & ((1u << shift) - 1u);
		half = 1u << (shift - 1);
		if (rem > half || (rem == half && (h & 1u)))
			++h;
		return (uint16_t)(sign | h);
	}
	h = ((uint32_t)ex << 10) | (man >> 13);
	rem = man & 0x1fffu;
	if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
		++h;
	return (uint16_t)(sign | h);
}

/* round to nearest even, same trick as the HLS kernel */
static inline float qw_rne(float v)
{
	volatile float t = v + 12582912.0f;
	return t - 12582912.0f;
}

/* Q8_0 quantization of n floats (n % 32 == 0) into n/32 34-byte blocks */
static inline void qw_quantize_q8(const float *x, uint32_t n, uint8_t *out)
{
	uint32_t b, t;
	for (b = 0; b < n / 32; ++b) {
		uint32_t am = 0;
		float amax, d, id;
		uint16_t dh;
		for (t = 0; t < 32; ++t) {
			uint32_t a = qw_f2u(x[b * 32 + t]) & 0x7fffffffu;
			if (a > am) am = a;
		}
		amax = qw_u2f(am);
		d = amax / 127.0f;
		id = d != 0.0f ? 1.0f / d : 0.0f;
		dh = qw_f2h(d);
		out[b * 34 + 0] = (uint8_t)(dh & 0xff);
		out[b * 34 + 1] = (uint8_t)(dh >> 8);
		for (t = 0; t < 32; ++t)
			out[b * 34 + 2 + t] = (uint8_t)(int8_t)(int)qw_rne(x[b * 32 + t] * id);
	}
}

/* dot of one Q8_0 weight row with a quantized activation */
static inline float qw_dot_q8(const uint8_t *w, const uint8_t *y, uint32_t nb)
{
	float s = 0.0f;
	uint32_t b, t;
	for (b = 0; b < nb; ++b) {
		const uint8_t *xb = w + (size_t)b * 34, *yb = y + (size_t)b * 34;
		int si = 0;
		float dx = qw_h2f((uint16_t)(xb[0] | (xb[1] << 8)));
		float dy = qw_h2f((uint16_t)(yb[0] | (yb[1] << 8)));
		for (t = 0; t < 32; ++t)
			si += (int)(int8_t)xb[2 + t] * (int)(int8_t)yb[2 + t];
		s += (float)si * (dx * dy);
	}
	return s;
}

typedef struct {
	const uint8_t *q, *k, *v, *o, *gate, *up, *down;   /* ggml Q8_0 rows */
	const float *anw, *fnw, *bq, *bk, *bv;
} qw_ref_layer;

typedef struct {
	int L;
	uint32_t V;
	qw_ref_layer l[QW_MAXLAYERS];
	const float *onorm;
	const uint8_t *lm;
	float eps;
} qw_ref_model;

static inline void qw_ref_rmsnorm_quant(const float *x, const float *w, float eps, uint8_t *yq)
{
	float ss = 0.0f, sc, xn[QW_D];
	int i;
	for (i = 0; i < QW_D; ++i) ss += x[i] * x[i];
	sc = 1.0f / sqrtf(ss / (float)QW_D + eps);
	for (i = 0; i < QW_D; ++i) xn[i] = (x[i] * sc) * w[i];
	qw_quantize_q8(xn, QW_D, yq);
}

/*
 * Run ntok tokens (positions pos0..pos0+ntok-1) through all layers, exactly as
 * the accelerator does for one launch.  kc[l], vc[l]: fp16 [cells][128].
 * x: [ntok][896] in/out residual (after the layers).  rope: [ntok][64] =
 * cos[32], sin[32].  If nout > 0 also computes logits[k][V] for token column
 * outidx[k].
 */
static inline void qw_ref_forward(const qw_ref_model *m, uint16_t **kc, uint16_t **vc, float *x,
				  int ntok, int pos0, const float *rope, int nout,
				  const int *outidx, float *logits)
{
	int l, t, i, h, d;
	static uint8_t yq[QW_NBF * 34], hq[QW_NBF * 34];
	static float qkv[QW_BMAX][QW_QKV_ROWS], ao[QW_BMAX][QW_D], g[QW_FF], u[QW_FF], hv[QW_FF], tmp[QW_D];
	static float sc[QW_MAXCTX];

	for (l = 0; l < m->L; ++l) {
		const qw_ref_layer *w = &m->l[l];
		for (t = 0; t < ntok; ++t) {
			const float *cs = rope + t * 64;
			qw_ref_rmsnorm_quant(x + t * QW_D, w->anw, m->eps, yq);
			for (i = 0; i < QW_QKV_ROWS; ++i) {
				const uint8_t *row = i < 896 ? w->q + (size_t)i * QW_NBD * 34
					: i < 1024 ? w->k + (size_t)(i - 896) * QW_NBD * 34
					: w->v + (size_t)(i - 1024) * QW_NBD * 34;
				float bias = i < 896 ? w->bq[i] : i < 1024 ? w->bk[i - 896] : w->bv[i - 1024];
				qkv[t][i] = qw_dot_q8(row, yq, QW_NBD) + bias;
			}
			for (h = 0; h < 16; ++h) {
				for (i = 0; i < 32; ++i) {
					float x0 = qkv[t][h * 64 + i], x1 = qkv[t][h * 64 + i + 32];
					qkv[t][h * 64 + i] = x0 * cs[i] - x1 * cs[32 + i];
					qkv[t][h * 64 + i + 32] = x0 * cs[32 + i] + x1 * cs[i];
				}
			}
			for (i = 0; i < 128; ++i) {
				kc[l][(size_t)(pos0 + t) * 128 + i] = qw_f2h(qkv[t][896 + i]);
				vc[l][(size_t)(pos0 + t) * 128 + i] = qw_f2h(qkv[t][1024 + i]);
			}
		}
		for (t = 0; t < ntok; ++t) {
			int n = pos0 + t + 1;
			for (h = 0; h < QW_NH; ++h) {
				int gk = h / 7, c;
				float mx = -1e30f, ls = 0.0f;
				for (c = 0; c < n; ++c) {
					float s = 0.0f;
					for (d = 0; d < 64; ++d)
						s += qkv[t][h * 64 + d] * qw_h2f(kc[l][(size_t)c * 128 + gk * 64 + d]);
					s *= 0.125f;
					sc[c] = s;
					if (s > mx) mx = s;
				}
				for (d = 0; d < 64; ++d) ao[t][h * 64 + d] = 0.0f;
				for (c = 0; c < n; ++c) {
					float wt = expf(sc[c] - mx);
					ls += wt;
					for (d = 0; d < 64; ++d)
						ao[t][h * 64 + d] += wt * qw_h2f(vc[l][(size_t)c * 128 + gk * 64 + d]);
				}
				for (d = 0; d < 64; ++d) ao[t][h * 64 + d] *= 1.0f / ls;
			}
		}
		for (t = 0; t < ntok; ++t) {
			qw_quantize_q8(ao[t], QW_D, yq);
			for (i = 0; i < QW_D; ++i)
				x[t * QW_D + i] += qw_dot_q8(w->o + (size_t)i * QW_NBD * 34, yq, QW_NBD);
			qw_ref_rmsnorm_quant(x + t * QW_D, w->fnw, m->eps, yq);
			for (i = 0; i < QW_FF; ++i) {
				g[i] = qw_dot_q8(w->gate + (size_t)i * QW_NBD * 34, yq, QW_NBD);
				u[i] = qw_dot_q8(w->up + (size_t)i * QW_NBD * 34, yq, QW_NBD);
				hv[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
			}
			qw_quantize_q8(hv, QW_FF, hq);
			for (i = 0; i < QW_D; ++i)
				tmp[i] = qw_dot_q8(w->down + (size_t)i * QW_NBF * 34, hq, QW_NBF);
			for (i = 0; i < QW_D; ++i)
				x[t * QW_D + i] += tmp[i];
		}
	}
	for (i = 0; i < nout; ++i) {
		uint32_t r;
		qw_ref_rmsnorm_quant(x + outidx[i] * QW_D, m->onorm, m->eps, yq);
		for (r = 0; r < m->V; ++r)
			logits[(size_t)i * m->V + r] = qw_dot_q8(m->lm + (size_t)r * QW_NBD * 34, yq, QW_NBD);
	}
}

#endif /* QWEN_REF_H */
