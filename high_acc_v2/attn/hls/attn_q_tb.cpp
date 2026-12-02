/*
 * attn_q_tb.cpp - C simulation test bench of attn_q: random half-precision KV caches, softmax attention computed
 * in double precision as the reference.  Prints "TEST PASSED".
 * Under cosim (__RTL_SIMULATION__) only a short context is run.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "attn_q.h"

static uint64_t rng = 0x243f6a8885a308d3ull;
static float frand(void)
{
	rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
	return (float) ((rng >> 11) & 0xffffff) / 8388608.0f - 1.0f;
}

static uint16_t f2h(float f)       /* round to nearest even, no overflow handling (inputs are small) */
{
	uint32_t b, s, m;
	int e;

	memcpy(&b, &f, 4);
	s = (b >> 16) & 0x8000u;
	e = (int) ((b >> 23) & 255) - 127 + 15;
	m = b & 0x7fffffu;
	if (e <= 0)
		return (uint16_t) s;                        /* never used: inputs are > 1e-4 or zero */
	{
		uint32_t r = ((uint32_t) e << 10) | (m >> 13), rem = m & 0x1fffu;

		if (rem > 0x1000u || (rem == 0x1000u && (r & 1)))
			r++;
		return (uint16_t) (s | r);
	}
}

static float h2f_ref(uint16_t h)
{
	const int e = (h >> 10) & 31, m = h & 1023;
	const float v = e == 0 ? 0.0f : ldexpf(1.0f + m / 1024.0f, e - 15);

	return (h & 0x8000) ? -v : v;
}

static uint16_t rnd_half(float scale)
{
	float x = frand() * scale;

	if (fabsf(x) < 1e-3f)
		x = 0.0f;
	return f2h(x);
}

static void put16(std::vector<att_beat_t> &v, size_t halfIndex, uint16_t h)
{
	const size_t beat = halfIndex / 8, lane = halfIndex % 8;

	v[beat].range(16 * lane + 15, 16 * lane) = h;
}

static int run(unsigned n_pos, float scale)
{
	const size_t row_h = (size_t) ATT_HKV * ATT_DK;                 /* halves per cache row */
	std::vector<att_beat_t> k(n_pos * ATT_ROW_BEATS + 1), v(n_pos * ATT_ROW_BEATS + 1), q(ATT_HQ * ATT_BPH + 1), out(ATT_HQ * 2 * ATT_BPH + 1);
	std::vector<float> kf(n_pos * row_h), vf(n_pos * row_h), qf(ATT_HQ * ATT_DK);
	unsigned status = 0;
	unsigned sbits;
	size_t i;

	for (i = 0; i < n_pos * row_h; i++) {
		const uint16_t a = rnd_half(1.5f), b = rnd_half(1.0f);

		put16(k, i, a);
		put16(v, i, b);
		kf[i] = h2f_ref(a);
		vf[i] = h2f_ref(b);
	}
	for (i = 0; i < (size_t) ATT_HQ * ATT_DK; i++) {
		const uint16_t a = rnd_half(2.0f);

		put16(q, i, a);
		qf[i] = h2f_ref(a);
	}
	memcpy(&sbits, &scale, 4);
	attn_q(k.data(), v.data(), q.data(), out.data(), n_pos, sbits, &status);
	if (status != ATT_ST_OK) {
		printf("FAIL n_pos=%u status 0x%x\n", n_pos, status);
		return 1;
	}
	double worst = 0, maxabs = 0;
	for (unsigned h = 0; h < ATT_HQ; h++) {
		const unsigned g = h / ATT_GS;
		std::vector<double> s(n_pos);
		double mx = -1e300, l = 0;

		for (unsigned p = 0; p < n_pos; p++) {
			double d = 0;

			for (unsigned t = 0; t < ATT_DK; t++)
				d += (double) qf[h * ATT_DK + t] * kf[p * row_h + g * ATT_DK + t];
			s[p] = d * scale;
			if (s[p] > mx) mx = s[p];
		}
		for (unsigned p = 0; p < n_pos; p++) { s[p] = exp(s[p] - mx); l += s[p]; }
		for (unsigned t = 0; t < ATT_DK; t++) {
			double a = 0;

			for (unsigned p = 0; p < n_pos; p++)
				a += s[p] * vf[p * row_h + g * ATT_DK + t];
			a /= l;
			{
				const size_t idx = (size_t) h * ATT_DK + t;
				uint32_t ub = out[idx / 4].range(32 * (idx % 4) + 31, 32 * (idx % 4)).to_uint();
				float got;

				memcpy(&got, &ub, 4);
				if (fabs(a - got) > worst) worst = fabs(a - got);
				if (fabs(a) > maxabs) maxabs = fabs(a);
			}
		}
	}
	printf("%s n_pos=%-5u scale=%.5f  worst abs err %.2e (max |out| %.3f)\n", worst <= 2e-5 * (1 + maxabs) ? "ok  " : "FAIL", n_pos, scale, worst, maxabs);
	return worst <= 2e-5 * (1 + maxabs) ? 0 : 1;
}

int main()
{
	int fails = 0;
	unsigned st = 0, dummy_bits = 0;
	std::vector<att_beat_t> d(4);

	attn_q(d.data(), d.data(), d.data(), d.data(), 0, dummy_bits, &st);
	if (st != ATT_ID) { printf("FAIL probe 0x%x\n", st); fails++; }
	attn_q(d.data(), d.data(), d.data(), d.data(), ATT_MAXCTX + 1, dummy_bits, &st);
	if (st != ATT_ST_BAD_N) { printf("FAIL bad n 0x%x\n", st); fails++; }
#ifdef __RTL_SIMULATION__
	fails += run(3, 0.0078125f);
#else
	const unsigned ns[] = { 1, 2, 3, 17, 64, 130, 513, ATT_MAXCTX };
	for (unsigned n : ns)
		fails += run(n, 0.0078125f);
	fails += run(40, 0.25f);        /* sharper softmax */
#endif
	printf(fails ? "TEST FAILED\n" : "TEST PASSED\n");
	return fails ? 1 : 0;
}
