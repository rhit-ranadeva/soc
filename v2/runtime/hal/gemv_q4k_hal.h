#ifndef GEMV_Q4K_HAL_H
#define GEMV_Q4K_HAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

void gemv_q4k_audit_matvec(bool offloaded);
bool gemv_q4k_available(void);
bool gemv_q4k_supports_columns(uint32_t columns);

bool gemv_k_run(bool q3, const void *weights, const void *activation, float *output,
                 size_t output_stride, uint32_t blocks, uint32_t rows, uint32_t columns);

uint32_t gemv_q4k_split_start(const void *weights, const void *activation, float *output,
                             uint32_t blocks, uint32_t rows);
bool gemv_q4k_split_finish(uint64_t *wait_ns, uint64_t *copy_ns, bool *ready);

#endif
