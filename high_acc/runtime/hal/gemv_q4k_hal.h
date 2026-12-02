#ifndef GEMV_Q4K_HAL_H
#define GEMV_Q4K_HAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool gemv_q4k_run(const void *weights, const void *activation, float *output,
                 size_t output_stride, uint32_t blocks, uint32_t rows, uint32_t columns);

#endif
