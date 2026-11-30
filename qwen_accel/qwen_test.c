/*
 * qwen_test.c - board bring-up test for /dev/fpga_qwen.  Run after
 *   insmod qwen_drv.ko
 * and BEFORE rebuilding / running llama.cpp.  Each stage isolates one more
 * part of the design, so the first failing stage tells you where to look:
 *
 *   1  device, mappings, mailbox read-back (CPU only)
 *   2  empty launch: IP reads the mailbox, writes status, copies x back (tests
 *      the OCM/DDR mailbox path, ctl AXI master, start/poll)
 *   3  bad descriptor is rejected (status word)
 *   4  final RMSNorm + Q8 quantize + lm_head GEMV (engines, repack format)
 *        for B = 1, 2 columns vs. the float reference
 *   5  whole layers (QKV, RoPE, KV write, attention, O, FFN): prefill 2
 *        tokens then decode 1 token that reads the cached KV rows
 *   6  weight-streaming bandwidth with a full-size 151936-row lm_head
 *
 * Usage: ./qwen_test [--layers N] [--vocab V] [--bw] [--skip-layers]
 */
#include "qwen_hal.h"
#include "qwen_ref.h"
#include <math.h>

static int fails;

static float frand(void) { return (float)rand() / (float)RAND_MAX; }

static uint8_t *rand_q8(uint32_t rows, uint32_t nb)
{
	size_t b, n = (size_t)rows * nb;
	uint8_t *w = (uint8_t *)malloc(n * 34);
	int t;

	for (b = 0; b < n; ++b) {
		uint16_t d = qw_f2h(0.001f + 0.003f * frand());

		w[b * 34] = d & 0xff;
		w[b * 34 + 1] = d >> 8;
		for (t = 0; t < 32; ++t)
			w[b * 34 + 2 + t] = (uint8_t)(int8_t)((rand() % 41) - 20);
	}
	return w;
}

static float *rand_f(size_t n, float base, float amp)
{
	float *p = (float *)malloc(n * 4);
	size_t i;

	for (i = 0; i < n; ++i)
		p[i] = base + amp * (frand() - 0.5f);
	return p;
}

static void make_rope(int pos, float *cs)
{
	int i;

	for (i = 0; i < 32; ++i) {
		float th = (float)pos * powf(1.0e6f, -2.0f * (float)i / 64.0f);

		cs[i] = cosf(th);
		cs[32 + i] = sinf(th);
	}
}

static int check(const char *what, const float *got, const float *ref, size_t n, float tmax, float trms)
{
	double mx = 0, se = 0, sr = 0, mref = 0;
	size_t i;
	int ok;

	for (i = 0; i < n; ++i) {
		double d = fabs((double)got[i] - (double)ref[i]);

		if (d != d) {
			printf("    %-24s NaN at %zu\n", what, i);
			return 1;
		}
		if (d > mx) mx = d;
		se += d * d;
		sr += (double)ref[i] * ref[i];
		if (fabs((double)ref[i]) > mref) mref = fabs((double)ref[i]);
	}
	ok = mx <= tmax * mref && sqrt(se / n) <= trms * sqrt(sr / n);
	printf("    %-24s max_abs=%.3g (%.2g of max|ref|) rms_rel=%.3g  %s\n", what, mx,
	       mx / (mref > 0 ? mref : 1), sqrt(se / n) / (sqrt(sr / n) > 0 ? sqrt(sr / n) : 1),
	       ok ? "OK" : "FAIL");
	return ok ? 0 : 1;
}

static void reset_arena(void)
{
	qw.wused = 4096;
	qw.kv_used = 0;
}

static void place4(const qw_vmat *a, const qw_vmat *b, uint32_t rpe, uint32_t nb, uint32_t base[4])
{
	if (qw_place_matrix(a, b, rpe, nb, base)) {
		fprintf(stderr, "arena too small for this test\n");
		exit(2);
	}
}

static uint32_t placef(const float *v, size_t n)
{
	uint32_t i;

	if (qw_place_f32(v, n, &i)) {
		fprintf(stderr, "arena too small for this test\n");
		exit(2);
	}
	return i;
}

/* ---------------------------------------------------------------- stages */
static void stage_empty(void)
{
	struct qw_job j;
	float x[QW_D], rope[64];
	int i;

	printf("[2] empty launch (mailbox round trip)\n");
	memset(&j, 0, sizeof(j));
	for (i = 0; i < QW_D; ++i) x[i] = (float)i * 0.5f - 7.0f;
	make_rope(0, rope);
	j.ntok = 1; j.B = 1; j.nlayers = 0; j.nout = 0; j.flags = 1; j.eps = 1e-6f;
	j.x = x; j.rope = rope;
	if (qw_launch(&j)) {
		printf("    launch failed\n");
		++fails;
		return;
	}
	fails += check("x copied back", qw_xdump(0), x, QW_D, 0.0f, 0.0f);
}

static void stage_bad(void)
{
	printf("[3] invalid descriptor is rejected\n");
	memset((void *)qw.mbox, 0, 64);
	qw.mbox[QW_W_MAGIC] = 0xdeadbeefu;
	qw.mbox[QW_W_STATUS] = 0;
	if (ioctl(qw.fd, QWEN_IOC_START) < 0) {
		printf("    START failed: %s\n", strerror(errno));
		++fails;
		return;
	}
	{
		double t0 = qw_now();

		while (!qw.mbox[QW_W_STATUS] && qw_now() - t0 < 5.0)
			;
	}
	if (qw.mbox[QW_W_STATUS] != QW_ST_BADDESC) {
		printf("    status 0x%08x, expected 0x%08x  FAIL\n", qw.mbox[QW_W_STATUS], QW_ST_BADDESC);
		++fails;
	} else {
		printf("    status 0x%08x  OK\n", qw.mbox[QW_W_STATUS]);
	}
}

static void stage_lmhead(uint32_t V)
{
	static const unsigned cols[2] = { 1, 2 };
	uint8_t *lm = rand_q8(V, QW_NBD);
	float *onorm = rand_f(QW_D, 1.0f, 0.2f);
	qw_vmat vm;
	uint32_t wlm[4], fnorm, ci;
	qw_ref_model m;

	printf("[4] final norm + quantize + lm_head, %u rows\n", V);
	reset_arena();
	vm.p[0] = lm; vm.p[1] = vm.p[2] = NULL; vm.n[0] = V; vm.n[1] = vm.n[2] = 0; vm.rb = QW_NBD * 34;
	place4(&vm, NULL, V / QW_NENG, QW_NBD, wlm);
	fnorm = placef(onorm, QW_D);
	memset(&m, 0, sizeof(m));
	m.L = 0; m.V = V; m.lm = lm; m.onorm = onorm; m.eps = 1e-6f;

	for (ci = 0; ci < 2; ++ci) {
		unsigned B = cols[ci], t, k;
		struct qw_job j;
		float x[4 * QW_D], rope[4 * 64], xr[4 * QW_D];
		int outidx[4] = { 0, 1, 0, 0 };
		float *ref = (float *)malloc((size_t)B * V * 4);
		char nm[32];

		memset(&j, 0, sizeof(j));
		for (t = 0; t < B; ++t) {
			for (k = 0; k < QW_D; ++k) x[t * QW_D + k] = 2.0f * (frand() - 0.5f);
			make_rope(0, rope + t * 64);
		}
		memcpy(xr, x, sizeof(x));
		j.ntok = B; j.B = B; j.nlayers = 0; j.nout = B; j.vrows = V; j.eps = m.eps; j.fnorm = fnorm;
		for (t = 0; t < B; ++t) j.outidx[t] = t;
		for (t = 0; t < QW_NENG; ++t) j.wlm[t] = wlm[t];
		j.x = x; j.rope = rope;
		if (qw_launch(&j)) {
			printf("    B=%u: launch failed\n", B);
			++fails;
			free(ref);
			continue;
		}
		qw_ref_forward(&m, NULL, NULL, xr, (int)B, 0, rope, (int)B, outidx, ref);
		snprintf(nm, sizeof(nm), "logits B=%u", B);
		fails += check(nm, qw_logits(0, V), ref, (size_t)B * V, 0.02f, 0.005f);
		free(ref);
	}
	free(lm);
	free(onorm);
}

static void stage_layers(int L, uint32_t V)
{
	qw_ref_model m;
	uint32_t tab[QW_MAXLAYERS][QW_TAB_STRIDE], wlm[4], fnorm;
	uint16_t *kc[QW_MAXLAYERS], *vc[QW_MAXLAYERS];
	const uint32_t maxcells = 64;
	int l, pos = 0, ci;
	static const struct { int B, ntok, nout, outidx; const char *name; } cases[] = {
		{ 2, 2, 1, 1, "prefill 2 tokens" },
		{ 1, 1, 1, 0, "decode 1 token (KV from DDR)" },
		{ 2, 1, 1, 0, "B=2 with 1 valid token" },
		{ 2, 2, 1, 1, "B=2 with 2 valid tokens" },
	};

	printf("[5] %d layer(s), vocab %u\n", L, V);
	reset_arena();
	memset(&m, 0, sizeof(m));
	memset(tab, 0, sizeof(tab));
	m.L = L; m.V = V; m.eps = 1e-6f;
	for (l = 0; l < L; ++l) {
		qw_ref_layer *w = &m.l[l];
		qw_vmat qkv, o, g, u, d;
		float qb[1152];
		uint8_t *kp, *vp;

		w->q = rand_q8(896, 28); w->k = rand_q8(128, 28); w->v = rand_q8(128, 28); w->o = rand_q8(896, 28);
		w->gate = rand_q8(4864, 28); w->up = rand_q8(4864, 28); w->down = rand_q8(896, 152);
		w->anw = rand_f(896, 1.0f, 0.2f); w->fnw = rand_f(896, 1.0f, 0.2f);
		w->bq = rand_f(896, 0.0f, 0.2f); w->bk = rand_f(128, 0.0f, 0.2f); w->bv = rand_f(128, 0.0f, 0.2f);
		qkv.p[0] = w->q; qkv.p[1] = w->k; qkv.p[2] = w->v; qkv.n[0] = 896; qkv.n[1] = 128; qkv.n[2] = 128;
		qkv.rb = 28 * 34;
		o.p[0] = w->o; o.p[1] = o.p[2] = NULL; o.n[0] = 896; o.n[1] = o.n[2] = 0; o.rb = 28 * 34;
		g = o; g.p[0] = w->gate; g.n[0] = 4864;
		u = o; u.p[0] = w->up; u.n[0] = 4864;
		d = o; d.p[0] = w->down; d.rb = 152 * 34;
		place4(&qkv, NULL, QW_QKV_ROWS / QW_NENG, 28, &tab[l][QW_T_WQKV]);
		place4(&o, NULL, QW_D / QW_NENG, 28, &tab[l][QW_T_WO]);
		place4(&g, &u, 2 * (QW_FF / QW_NENG), 28, &tab[l][QW_T_WGU]);
		place4(&d, NULL, QW_D / QW_NENG, 152, &tab[l][QW_T_WD]);
		tab[l][QW_T_ANW] = placef(w->anw, 896);
		tab[l][QW_T_FNW] = placef(w->fnw, 896);
		memcpy(qb, w->bq, 896 * 4); memcpy(qb + 896, w->bk, 128 * 4); memcpy(qb + 1024, w->bv, 128 * 4);
		tab[l][QW_T_QKVB] = placef(qb, 1152);
		kp = (uint8_t *)qw_alloc_kv(maxcells * 256);
		vp = (uint8_t *)qw_alloc_kv(maxcells * 256);
		if (!kp || !vp) { fprintf(stderr, "no KV space\n"); exit(2); }
		memset(kp, 0, maxcells * 256);
		memset(vp, 0, maxcells * 256);
		tab[l][QW_T_KC] = qw_index(kp);
		tab[l][QW_T_VC] = qw_index(vp);
		kc[l] = (uint16_t *)calloc(maxcells * 128, 2);
		vc[l] = (uint16_t *)calloc(maxcells * 128, 2);
	}
	{
		qw_vmat lmv;
		uint8_t *lm = rand_q8(V, 28);
		float *on = rand_f(896, 1.0f, 0.2f);

		lmv.p[0] = lm; lmv.p[1] = lmv.p[2] = NULL; lmv.n[0] = V; lmv.n[1] = lmv.n[2] = 0; lmv.rb = 28 * 34;
		place4(&lmv, NULL, V / QW_NENG, 28, wlm);
		fnorm = placef(on, 896);
		m.lm = lm; m.onorm = on;
	}
	qw_set_table(&tab[0][0], (uint32_t)L);

	for (ci = 0; ci < 4; ++ci) {
		struct qw_job j;
		float x[4 * QW_D], xr[4 * QW_D], rope[4 * 64];
		int outidx[4] = { cases[ci].outidx, 0, 0, 0 };
		float *ref = (float *)malloc((size_t)V * 4);
		int t, i, nfail = 0;

		printf("  launch %d: %s (pos0=%d)\n", ci + 1, cases[ci].name, pos);
		memset(x, 0, sizeof(x));
		for (t = 0; t < cases[ci].ntok; ++t)
			for (i = 0; i < QW_D; ++i) x[t * QW_D + i] = 2.0f * (frand() - 0.5f);
		for (t = 0; t < cases[ci].ntok; ++t) make_rope(pos + t, rope + t * 64);
		memset(&j, 0, sizeof(j));
		j.ntok = cases[ci].ntok; j.B = cases[ci].B; j.pos0 = pos; j.nout = 1; j.outidx[0] = cases[ci].outidx;
		j.nlayers = L; j.vrows = V; j.eps = m.eps; j.flags = 1; j.fnorm = fnorm;
		for (t = 0; t < QW_NENG; ++t) j.wlm[t] = wlm[t];
		j.x = x; j.rope = rope;
		if (qw_launch(&j)) {
			printf("    launch failed\n");
			++fails;
			free(ref);
			continue;
		}
		memcpy(xr, x, sizeof(x));
		qw_ref_forward(&m, kc, vc, xr, cases[ci].ntok, pos, rope, 1, outidx, ref);
		nfail += check("residual", qw_xdump(0), xr, (size_t)cases[ci].ntok * QW_D, 0.02f, 0.005f);
		nfail += check("logits", qw_logits(0, V), ref, V, 0.05f, 0.01f);
		for (l = 0; l < L; ++l) {
			const uint16_t *hk = (const uint16_t *)(qw.arena + (size_t)tab[l][QW_T_KC] * 16);
			float a[512], b[512];
			int n = 0;

			for (t = 0; t < cases[ci].ntok && n < 512 - 128 + 1; ++t)
				for (i = 0; i < 128; ++i, ++n) {
					a[n] = qw_h2f(hk[(size_t)(pos + t) * 128 + i]);
					b[n] = qw_h2f(kc[l][(size_t)(pos + t) * 128 + i]);
				}
			if (l == 0 || nfail)
				nfail += check(l ? "K rows (later layer)" : "K rows layer 0", a, b, (size_t)n, 0.05f, 0.02f);
		}
		fails += nfail;
		pos += cases[ci].ntok;
		free(ref);
	}
}

static void stage_bw(void)
{
	const uint32_t V = 151936;
	uint8_t *lm;
	float *onorm = rand_f(QW_D, 1.0f, 0.2f);
	qw_vmat vm;
	uint32_t wlm[4], fnorm;
	struct qw_job j;
	float x[QW_D], rope[64];
	int r, i;
	double t0, best = 1e9, tot;

	printf("[6] weight streaming bandwidth, full lm_head (%u rows, %.0f MiB)\n", V,
	       (double)V * 28 * 34 / (1 << 20));
	reset_arena();
	/* random bytes are fine here: only the data rate matters */
	lm = (uint8_t *)malloc((size_t)V * 28 * 34);
	if (!lm) { printf("    out of memory\n"); return; }
	{
		uint32_t s = 2463534242u;
		size_t n4 = (size_t)V * 28 * 34 / 4, q;

		for (q = 0; q < n4; ++q) {
			s ^= s << 13; s ^= s >> 17; s ^= s << 5;
			memcpy(lm + q * 4, &s, 4);
		}
	}
	vm.p[0] = lm; vm.p[1] = vm.p[2] = NULL; vm.n[0] = V; vm.n[1] = vm.n[2] = 0; vm.rb = 28 * 34;
	t0 = qw_now();
	if (qw_place_matrix(&vm, NULL, V / QW_NENG, 28, wlm)) {
		printf("    arena too small, skipped\n");
		free(lm);
		return;
	}
	printf("    uploaded in %.2f s\n", qw_now() - t0);
	fnorm = placef(onorm, QW_D);
	for (i = 0; i < QW_D; ++i) x[i] = 2.0f * (frand() - 0.5f);
	make_rope(0, rope);
	memset(&j, 0, sizeof(j));
	j.ntok = 1; j.B = 1; j.nout = 1; j.vrows = V; j.eps = 1e-6f; j.fnorm = fnorm;
	for (i = 0; i < QW_NENG; ++i) j.wlm[i] = wlm[i];
	j.x = x; j.rope = rope;
	tot = (double)V * 28 * 34;
	for (r = 0; r < 5; ++r) {
		t0 = qw_now();
		if (qw_launch(&j)) { printf("    launch failed\n"); ++fails; break; }
		t0 = qw_now() - t0;
		if (t0 < best) best = t0;
		printf("    run %d: %.1f ms  %.2f GB/s\n", r, t0 * 1e3, tot / t0 / 1e9);
	}
	printf("    best %.2f GB/s -> a 525 MB token would take %.0f ms (%.1f tok/s upper bound)\n",
	       tot / best / 1e9, 525e6 / (tot / best) * 1e3, (tot / best) / 525e6);
	free(lm);
	free(onorm);
}

int main(int argc, char **argv)
{
	int layers = 1, bw = 0, skip_layers = 0, a;
	uint32_t vocab = 2048;

	for (a = 1; a < argc; ++a) {
		if (!strcmp(argv[a], "--layers") && a + 1 < argc) layers = atoi(argv[++a]);
		else if (!strcmp(argv[a], "--vocab") && a + 1 < argc) vocab = (uint32_t)atoi(argv[++a]);
		else if (!strcmp(argv[a], "--bw")) bw = 1;
		else if (!strcmp(argv[a], "--skip-layers")) skip_layers = 1;
		else { fprintf(stderr, "usage: %s [--layers N] [--vocab V] [--bw] [--skip-layers]\n", argv[0]); return 2; }
	}
	if (layers < 0 || layers > QW_MAXLAYERS || vocab < 32 || (vocab & 3)) { fprintf(stderr, "bad arguments\n"); return 2; }
	srand(1234);

	printf("[1] device and mailbox\n");
	if (qw_hal_open()) {
		printf("    cannot use %s (insmod qwen_drv.ko after loading the bitstream)\n", QWEN_DEVICE);
		return 1;
	}
	printf("    arena %.0f MiB, io %.0f KiB (%s), mailbox %u B in %s, driver v%u\n",
	       (double)qw.info.arena_size / (1 << 20), (double)qw.info.io_size / 1024,
	       qw.info.io_cached ? "cached" : "coherent", (unsigned)qw.info.mbox_size,
	       qw.info.mbox_in_ocm ? "OCM" : "DDR", qw.info.version);
	{
		unsigned i, bad = 0;

		for (i = 0; i < QW_MBOX_WORDS; ++i) qw.mbox[i] = 0x9e3779b1u * (i + 1);
		qw_dsb();
		for (i = 0; i < QW_MBOX_WORDS; ++i) bad += qw.mbox[i] != 0x9e3779b1u * (i + 1);
		memset((void *)qw.mbox, 0, QW_MBOX_BYTES);
		printf("    mailbox read-back %s\n", bad ? "FAIL" : "OK");
		fails += bad != 0;
	}
	stage_empty();
	stage_bad();
	stage_lmhead(vocab);
	if (!skip_layers && layers > 0)
		stage_layers(layers, vocab);
	if (bw)
		stage_bw();
	printf(fails ? "\nRESULT: %d check(s) FAILED\n" : "\nRESULT: ALL PASSED\n", fails);
	return fails ? 1 : 0;
}
