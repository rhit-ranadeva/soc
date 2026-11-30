/*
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
