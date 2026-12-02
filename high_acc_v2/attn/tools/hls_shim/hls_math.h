// hls_math.h - host-side stand-in (libm).  The real hls::expf differs in the last bits only.
#ifndef QW_SHIM_HLS_MATH_H
#define QW_SHIM_HLS_MATH_H
#include <math.h>
namespace hls {
static inline float expf(float x) { return ::expf(x); }
static inline float sqrtf(float x) { return ::sqrtf(x); }
}  // namespace hls
#endif
