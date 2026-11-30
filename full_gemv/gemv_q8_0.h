// gemv_q8_0.h -- bus-mastering Q8_0 x Q8_0 GEMV accelerator (Vitis HLS 2022.2)
//
// Replaces the whole row loop of ggml_compute_forward_mul_mat() for decode
// (ne11 == 1, src0 = Q8_0 weights, src1 = Q8_0-quantized activation):
//
//     for (row = 0; row < rows; ++row)
//         out[row] = ggml_vec_dot_q8_0_q8_0(n, W + row*row_bytes, y);
//
// ONE start() computes up to 2 * GEMV_MAX_ROWS output elements.  The two
// halves of the matrix run on two independent engines, each with its own AXI
// master (bundle gmem0 / gmem1) so that two HP ports of the PS can be used.
// Engine 1 is simply idle when rows1 == 0 (use that for a one-port system).
//
// DATA FORMAT (identical to ggml block_q8_0, little endian, NOT repacked):
//     34-byte block = { fp16 d; int8 qs[32]; }     row = nb consecutive blocks
// Weight rows MUST be stored back-to-back (row stride == nb * 34 bytes), which
// is what ggml has for every weight tensor (nb01 == row size).
#ifndef GEMV_Q8_0_H
#define GEMV_Q8_0_H

#include <stdint.h>
#include <ap_int.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------- constants
enum {
    GEMV_QK            = 32,      // elements per block
    GEMV_BLOCK_BYTES   = 34,      // 2 (fp16 scale) + 32 (int8)
    GEMV_MAX_BLOCKS    = 1024,    // nb limit  -> n <= 32768 elements per row
    GEMV_MAX_ROWS      = 262144,  // per-engine row limit (2^18)

    GEMV_STATUS_DONE   = 2,       // same encoding as the Lab-3 ABI
    GEMV_STATUS_ERROR  = 4,       // DONE | ERROR == 6: bad nb / rows

    // m_axi `depth=` values.  They matter ONLY for C/RTL co-simulation (the
    // verification adapter sizes its memory models from them) and are
    // repeated as literals in the INTERFACE pragmas in gemv_q8_0.cpp -- keep
    // the two in sync.  The testbench allocates exactly this many elements.
    GEMV_DEPTH_W       = 4352,    // 128-bit words: 2 rows x 1024 blocks x 34 B / 16
    GEMV_DEPTH_Y       = 2176,    // 128-bit words: 1024 blocks x 34 B / 16
    GEMV_DEPTH_OUT     = 64       // floats per engine
};

// One 128-bit AXI beat.  Byte 0 of the stream is bits [7:0].
typedef ap_uint<128> gemv_word_t;

// ------------------------------------------------------------------ top level
//
//  w0,w1    weight rows for engine 0 / 1 (16-byte aligned, rows back-to-back).
//           Engine 1 may point into the same array as engine 0
//           (w1 = w0 + rows0*nb*34 bytes) provided that address is 16-byte
//           aligned, i.e. rows0*nb is a multiple of 8 (always true when rows0
//           is a multiple of 8).  Separate buffers are equally fine.
//  y0,y1    the Q8_0-quantized activation, nb blocks, 16-byte aligned.  Each
//           engine fetches its own copy, so y0 and y1 may be the same address.
//  out0/1   row results, float32, 4-byte aligned.  Engine 0 writes
//           out0[0..rows0-1], engine 1 writes out1[0..rows1-1]
//           (out1 = out0 + rows0 for one contiguous result vector).
//  nb       blocks per row (= ne00 / 32), 1..GEMV_MAX_BLOCKS
//  rows0/1  rows handled by each engine, 0..GEMV_MAX_ROWS (0 = engine idle)
//  status   GEMV_STATUS_DONE on success, DONE|ERROR on invalid arguments
//           (invalid -> nothing is read or written besides status)
//
// Every buffer is read/written with whole 128-bit beats: a weight/activation
// buffer must be readable up to the next 16-byte boundary after its last
// byte (pad allocations to a multiple of 16 bytes).
void gemv_q8_0_accel(const gemv_word_t *w0, const gemv_word_t *y0, float *out0,
                     const gemv_word_t *w1, const gemv_word_t *y1, float *out1,
                     uint32_t nb, uint32_t rows0, uint32_t rows1,
                     uint32_t *status);

#ifdef __cplusplus
}
#endif

// Requested AXI-Lite register map (explicit offsets in the pragmas).  Pointer
// arguments are 64-bit (lo word at the offset, hi word at +4).  ALWAYS compare
// against the generated  xgemv_q8_0_accel_hw.h  after synthesis.
enum {
    GEMV_REG_AP_CTRL = 0x00,  // bit0 start, bit1 done(COR), bit2 idle, bit3 ready
    GEMV_REG_GIE     = 0x04,
    GEMV_REG_IER     = 0x08,
    GEMV_REG_ISR     = 0x0c,
    GEMV_REG_W0      = 0x10,
    GEMV_REG_Y0      = 0x20,
    GEMV_REG_OUT0    = 0x30,
    GEMV_REG_W1      = 0x40,
    GEMV_REG_Y1      = 0x50,
    GEMV_REG_OUT1    = 0x60,
    GEMV_REG_NB      = 0x70,
    GEMV_REG_ROWS0   = 0x80,
    GEMV_REG_ROWS1   = 0x90,
    GEMV_REG_STATUS  = 0xA0   // +4: status_ap_vld (clear on read)
};

#endif
