#ifndef GEMV_Q4K_HAL_H
#define GEMV_Q4K_HAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* true if the accelerator is enabled and may take a product with this many columns (prompt batch) */
bool gemv_q4k_supports_columns(uint32_t columns);

/* output[column * output_stride + row * 4] for column < columns, row < rows;
 * weights are native GGML Q4_K rows (blocks * 144 bytes), activation native Q8_K columns (blocks * 292 bytes). */
bool gemv_q4k_run(const void *weights, const void *activation, float *output,
                 size_t output_stride, uint32_t blocks, uint32_t rows, uint32_t columns);

#endif
