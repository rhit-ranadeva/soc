/*
 * attn_q.cpp - attention for one query token over the KV cache of one layer (Vitis HLS 2022.2).
 *
 * Two passes over the cache, both streaming it linearly from DDR at (at most) the speed of the AXI port:
 *   pass 1  K rows -> scores S[h][p] = scale * q[h].K[p]   (kept on chip) and the maximum per head
 *   pass 2  p = exp(S - max), l = sum p, acc[h][:] += p * V[p]  (V rows streamed), out = acc / l
 * The K (V) beat of a KV head is applied to all ATT_GS query heads that share it, so every cache byte is read once.
 * ATT_QH query heads are processed per cycle (II = ATT_GS/ATT_QH cycles per beat).
 *
 * Numerics: half inputs converted to float (subnormal halves flushed to zero), float products and sums,
 * plain softmax (not the online rescaling of ggml): equal to ggml's result up to float rounding.
 */
#include "attn_q.h"
#include <hls_stream.h>
#include <hls_math.h>
#include <stdint.h>
#include <string.h>

static_assert(ATT_DK == 128, "the beat state machine assumes 16 beats per head row");
static_assert(ATT_GS % ATT_QH == 0, "ATT_QH must divide the group size");

struct P4 { float p[ATT_GS]; };

static inline float bits2f(uint32_t u)
{
	union { uint32_t u; float f; } c;

	c.u = u;
	return c.f;
}

static inline uint32_t f2bits(float f)
{
	union { uint32_t u; float f; } c;

	c.f = f;
	return c.u;
}

static inline float h2f(uint32_t h)
{
	const uint32_t e = (h >> 10) & 31u;

	if (e == 0)
		return bits2f((h & 0x8000u) << 16);                       /* +-0 (subnormals flushed) */
	return bits2f(((h & 0x8000u) << 16) | ((e == 31 ? 255u : e + 112u) << 23) | ((h & 1023u) << 13));
}

static inline void unpack8(const att_beat_t &b, float f[8])
{
#pragma HLS INLINE
	for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
		const ap_uint<16> u = b.range(16 * e + 15, 16 * e);

		f[e] = h2f(u.to_uint());
	}
}

static inline float sum8(const float p[8])
{
#pragma HLS INLINE
	return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

/* ------------------------------------------------------------------------------------------ q */
static void load_q(const att_beat_t *q, float qa[ATT_HKV][ATT_GS][ATT_BPH][8])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=qa complete dim=2
#pragma HLS ARRAY_PARTITION variable=qa complete dim=4
	for (unsigned h = 0; h < ATT_HQ; h++) {
		for (unsigned b = 0; b < ATT_BPH; b++) {
#pragma HLS PIPELINE II=1
			const att_beat_t beat = q[h * ATT_BPH + b];
			float f[8];

			unpack8(beat, f);
			for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
				qa[h / ATT_GS][h % ATT_GS][b][e] = f[e];
			}
		}
	}
}

/* ------------------------------------------------------------------------------------- pass 1 */
static void fetch_stream(const att_beat_t *src, unsigned beats, hls::stream<att_beat_t> &out)
{
#pragma HLS INLINE off
	for (unsigned i = 0; i < beats; i++) {
#pragma HLS PIPELINE II=1
		out.write(src[i]);
	}
}

static void score_stage(hls::stream<att_beat_t> &kq, const float qa[ATT_HKV][ATT_GS][ATT_BPH][8],
			float S[ATT_HQ][ATT_MAXCTX], float mx[ATT_HQ], unsigned n_pos, float scale)
{
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=qa complete dim=2
#pragma HLS ARRAY_PARTITION variable=qa complete dim=4
#pragma HLS ARRAY_PARTITION variable=S complete dim=1
#pragma HLS ARRAY_PARTITION variable=mx complete
	float part[ATT_GS][8];
	float mxl[ATT_HQ];
	float kf[8];
#pragma HLS ARRAY_PARTITION variable=part complete dim=0
#pragma HLS ARRAY_PARTITION variable=mxl complete
#pragma HLS ARRAY_PARTITION variable=kf complete
	unsigned pos = 0, g = 0, b = 0, jc = 0;
	const unsigned total = n_pos * ATT_HKV * ATT_BPH * ATT_JC;

	for (int h = 0; h < ATT_HQ; h++) {
#pragma HLS UNROLL
		mxl[h] = -3.0e38f;
	}
	for (unsigned it = 0; it < total; it++) {
#pragma HLS PIPELINE II=1
		if (jc == 0) {
			const att_beat_t beat = kq.read();

			unpack8(beat, kf);
		}
		for (int jj = 0; jj < ATT_QH; jj++) {
#pragma HLS UNROLL
			const unsigned j = jc * ATT_QH + jj;
			float prod[8];

			for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
				prod[e] = qa[g][j][b][e] * kf[e];
			}
			const float x = sum8(prod);
			const unsigned r = b & 7u;
			const float nv = (b < 8 ? 0.0f : part[j][r]) + x;

			part[j][r] = nv;
			if (b == ATT_BPH - 1) {                              /* row of this head complete */
				float pp[8];

				for (int t = 0; t < 8; t++) {
#pragma HLS UNROLL
					pp[t] = (t == (int) r) ? nv : part[j][t];
				}
				const float s = sum8(pp) * scale;
				const unsigned h = g * ATT_GS + j;

				S[h][pos] = s;
				if (s > mxl[h])
					mxl[h] = s;
			}
		}
		if (++jc == ATT_JC) {
			jc = 0;
			if (++b == ATT_BPH) {
				b = 0;
				if (++g == ATT_HKV) {
					g = 0;
					pos++;
				}
			}
		}
	}
	for (int h = 0; h < ATT_HQ; h++) {
#pragma HLS UNROLL
		mx[h] = mxl[h];
	}
}

static void pass1(const att_beat_t *k, const float qa[ATT_HKV][ATT_GS][ATT_BPH][8], float S[ATT_HQ][ATT_MAXCTX],
		  float mx[ATT_HQ], unsigned n_pos, float scale)
{
#pragma HLS INLINE off
#pragma HLS DATAFLOW
#pragma HLS ARRAY_PARTITION variable=qa complete dim=2
#pragma HLS ARRAY_PARTITION variable=qa complete dim=4
#pragma HLS ARRAY_PARTITION variable=S complete dim=1
	hls::stream<att_beat_t> kq("kq");
#pragma HLS STREAM variable=kq depth=64
	fetch_stream(k, n_pos * ATT_ROW_BEATS, kq);
	score_stage(kq, qa, S, mx, n_pos, scale);
}

/* ------------------------------------------------------------------------------------- pass 2 */
static void exp_stage(const float S[ATT_HQ][ATT_MAXCTX], const float mx[ATT_HQ], unsigned n_pos,
		      hls::stream<P4> &pq, float l[ATT_HQ])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=S complete dim=1
	float acc[ATT_HQ];
#pragma HLS ARRAY_PARTITION variable=acc complete
	for (unsigned pos = 0; pos < n_pos; pos++) {
		for (unsigned g = 0; g < ATT_HKV; g++) {
#pragma HLS PIPELINE II=4
			P4 pp;

			for (int j = 0; j < ATT_GS; j++) {
#pragma HLS UNROLL
				const unsigned h = g * ATT_GS + j;
				const float e = hls::expf(S[h][pos] - mx[h]);

				pp.p[j] = e;
				acc[h] = (pos == 0 ? 0.0f : acc[h]) + e;
			}
			pq.write(pp);
		}
	}
	for (int h = 0; h < ATT_HQ; h++) {
#pragma HLS UNROLL
		l[h] = acc[h];
	}
}

static void value_stage(hls::stream<att_beat_t> &vq, hls::stream<P4> &pq, float acc[ATT_HKV][ATT_GS][ATT_BPH][8],
			unsigned n_pos)
{
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=acc complete dim=2
#pragma HLS ARRAY_PARTITION variable=acc complete dim=4
	float vf[8];
	float pj[ATT_GS];
#pragma HLS ARRAY_PARTITION variable=vf complete
#pragma HLS ARRAY_PARTITION variable=pj complete
	unsigned pos = 0, g = 0, b = 0, jc = 0;
	const unsigned total = n_pos * ATT_HKV * ATT_BPH * ATT_JC;

	for (unsigned it = 0; it < total; it++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc inter false
		if (jc == 0) {
			const att_beat_t beat = vq.read();

			unpack8(beat, vf);
			if (b == 0) {
				const P4 pp = pq.read();

				for (int j = 0; j < ATT_GS; j++) {
#pragma HLS UNROLL
					pj[j] = pp.p[j];
				}
			}
		}
		for (int jj = 0; jj < ATT_QH; jj++) {
#pragma HLS UNROLL
			const unsigned j = jc * ATT_QH + jj;

			for (int e = 0; e < 8; e++) {
#pragma HLS UNROLL
				const float old = (pos == 0) ? 0.0f : acc[g][j][b][e];

				acc[g][j][b][e] = old + pj[j] * vf[e];
			}
		}
		if (++jc == ATT_JC) {
			jc = 0;
			if (++b == ATT_BPH) {
				b = 0;
				if (++g == ATT_HKV) {
					g = 0;
					pos++;
				}
			}
		}
	}
}

static void pass2(const att_beat_t *v, const float S[ATT_HQ][ATT_MAXCTX], const float mx[ATT_HQ],
		  float acc[ATT_HKV][ATT_GS][ATT_BPH][8], float l[ATT_HQ], unsigned n_pos)
{
#pragma HLS INLINE off
#pragma HLS DATAFLOW
#pragma HLS ARRAY_PARTITION variable=S complete dim=1
#pragma HLS ARRAY_PARTITION variable=acc complete dim=2
#pragma HLS ARRAY_PARTITION variable=acc complete dim=4
	hls::stream<att_beat_t> vq("vq");
	hls::stream<P4> pq("pq");
#pragma HLS STREAM variable=vq depth=64
#pragma HLS STREAM variable=pq depth=8
	fetch_stream(v, n_pos * ATT_ROW_BEATS, vq);
	exp_stage(S, mx, n_pos, pq, l);
	value_stage(vq, pq, acc, n_pos);
}

static void write_out(att_beat_t *out, const float acc[ATT_HKV][ATT_GS][ATT_BPH][8], const float l[ATT_HQ])
{
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=acc complete dim=2
#pragma HLS ARRAY_PARTITION variable=acc complete dim=4
	float inv[ATT_HQ];
#pragma HLS ARRAY_PARTITION variable=inv complete
	for (int h = 0; h < ATT_HQ; h++) {
#pragma HLS UNROLL
		inv[h] = 1.0f / l[h];
	}
	for (unsigned h = 0; h < ATT_HQ; h++) {
		for (unsigned c = 0; c < 2 * ATT_BPH; c++) {            /* 4 floats per beat: two beats per 8 dims */
#pragma HLS PIPELINE II=1
			const unsigned b = c >> 1, e0 = (c & 1u) * 4;
			att_beat_t w;

			for (int t = 0; t < 4; t++) {
#pragma HLS UNROLL
				w.range(32 * t + 31, 32 * t) = f2bits(acc[h / ATT_GS][h % ATT_GS][b][e0 + t] * inv[h]);
			}
			out[h * 2 * ATT_BPH + c] = w;
		}
	}
}

extern "C" void attn_q(const att_beat_t *k, const att_beat_t *v, const att_beat_t *q, att_beat_t *out,
		       unsigned n_pos, unsigned scale_bits, unsigned *status)
{
#pragma HLS INTERFACE m_axi port=k   offset=slave bundle=gmem depth=65536 max_read_burst_length=256 num_read_outstanding=4 max_write_burst_length=64 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=v   offset=slave bundle=gmem depth=65536 max_read_burst_length=256 num_read_outstanding=4 max_write_burst_length=64 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=q   offset=slave bundle=gmem depth=256   max_read_burst_length=256 num_read_outstanding=4 max_write_burst_length=64 num_write_outstanding=2
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem depth=512   max_read_burst_length=256 num_read_outstanding=4 max_write_burst_length=64 num_write_outstanding=2
#pragma HLS INTERFACE s_axilite port=return     bundle=CTRL
#pragma HLS INTERFACE s_axilite port=k          bundle=CTRL offset=0x10
#pragma HLS INTERFACE s_axilite port=v          bundle=CTRL offset=0x20
#pragma HLS INTERFACE s_axilite port=q          bundle=CTRL offset=0x30
#pragma HLS INTERFACE s_axilite port=out        bundle=CTRL offset=0x40
#pragma HLS INTERFACE s_axilite port=n_pos      bundle=CTRL offset=0x50
#pragma HLS INTERFACE s_axilite port=scale_bits bundle=CTRL offset=0x60
#pragma HLS INTERFACE s_axilite port=status     bundle=CTRL offset=0x70
	if (n_pos == 0) {
		*status = ATT_ID;
		return;
	}
	if (n_pos > ATT_MAXCTX) {
		*status = ATT_ST_BAD_N;
		return;
	}
	float qa[ATT_HKV][ATT_GS][ATT_BPH][8];
	float acc[ATT_HKV][ATT_GS][ATT_BPH][8];
	float S[ATT_HQ][ATT_MAXCTX];
	float mx[ATT_HQ], l[ATT_HQ];
#pragma HLS ARRAY_PARTITION variable=qa complete dim=2
#pragma HLS ARRAY_PARTITION variable=qa complete dim=4
#pragma HLS ARRAY_PARTITION variable=acc complete dim=2
#pragma HLS ARRAY_PARTITION variable=acc complete dim=4
#pragma HLS ARRAY_PARTITION variable=S complete dim=1
#pragma HLS ARRAY_PARTITION variable=mx complete
#pragma HLS ARRAY_PARTITION variable=l complete

	load_q(q, qa);
	pass1(k, qa, S, mx, n_pos, bits2f(scale_bits));
	pass2(v, S, mx, acc, l, n_pos);
	write_out(out, acc, l);
	*status = ATT_ST_OK;
}
