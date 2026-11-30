/*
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
