#pragma once

#include <ap_int.h>
#include <stdint.h>

constexpr uint32_t Q4K_LINEAR_WEIGHT_FLAG = 0x80000000u;
constexpr uint32_t Q4K_PACKED_Q3_FLAG = 0x40000000u;
constexpr uint32_t Q4K_MIXED_QUERY = 0x514d4958u;
constexpr uint32_t Q4K_LINEAR_QUERY = 0x514c494eu;

using q4k_beat = ap_uint<128>;
using q4k_result = ap_uint<64>;

enum {
    Q4K_WEIGHT_BYTES = 144,
    Q4K_ACTIVATION_BYTES = 292,
    Q4K_MAX_BLOCKS = 128,
    Q4K_MAX_ROWS = 8192,
    Q4K_TEST_WEIGHTS = 1728,
    Q4K_TEST_ACTIVATION = 584,
    Q4K_TEST_ROWS = 16,
    Q4K_SG_TEST_PAGES = 12,
    Q4K_SG_TEST_WEIGHTS = Q4K_SG_TEST_PAGES * 256,
};

// The two engines read contiguous GGML Q4_K rows from independent DDR
// buffers. Activation vectors contain native, unpadded Q8_K records
// with only the final AXI beat padded. Output rows contain one or two FP32
// results as a low/high 32-bit pair, with the unused lane zeroed.
extern "C" void gemv_q4k_pair(const q4k_beat *weights0, const q4k_beat *weights1,
                             const q4k_beat *activation, q4k_result *output0,
                             q4k_result *output1, uint32_t blocks, uint32_t rows0,
                             uint32_t rows1, uint32_t vectors, uint32_t &status);

// Each table contains DMA addresses of 4 KiB pages in logical order.
// On hardware weights0 and weights1 are zero-based AXI apertures. In
// simulation the page values are byte offsets into the supplied arrays.
// Offsets are relative to the start of each page table and are 16-byte aligned.
extern "C" void gemv_q4k_sg_pair(const q4k_beat *weights0, const q4k_beat *weights1,
                                const ap_uint<64> *pages0, const ap_uint<64> *pages1,
                                const q4k_beat *activation, q4k_result *output0,
                                q4k_result *output1, uint32_t offset0, uint32_t offset1,
                                uint32_t blocks, uint32_t rows0, uint32_t rows1,
                                uint32_t vectors, uint32_t &status);
