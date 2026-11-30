#ifndef ATTN_GGML_HPP
#define ATTN_GGML_HPP
/* Included at file scope in ggml-cpu/ops.cpp after its ggml declarations. */
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <time.h>
#include "attn_fpga_hal.h"

namespace attn_fpga {
using byte = unsigned char;

static bool dim4(const ggml_tensor *t, int64_t a, int64_t b, int64_t c, int64_t d) {
    return t && t->data && t->ne[0]==a && t->ne[1]==b && t->ne[2]==c && t->ne[3]==d;
}

static const char *unsupported(const ggml_compute_params *p, const ggml_tensor *dst) {
    const ggml_tensor *q=dst->src[0], *k=dst->src[1], *v=dst->src[2];
    const ggml_tensor *mask=dst->src[3], *rows=dst->src[5];
    if (p->use_ref || !p->wdata || p->wsize < sizeof(int)) return "reference mode or workspace";
    if (!dim4(q, ATTN_DIM, 1, ATTN_Q_HEADS, 1)) return "query shape (decode only)";
    if (!k || k->ne[1]<1 || !dim4(k, ATTN_DIM, k->ne[1], ATTN_KV_HEADS, 1) ||
        !dim4(v, ATTN_DIM, k->ne[1], ATTN_KV_HEADS, 1)) return "KV shape";
    if (q->type!=GGML_TYPE_F32 || k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 ||
        ggml_get_type_traits_cpu(k->type)->vec_dot_type!=GGML_TYPE_F32) return "Q/K/V precision";
    if (dst->type!=GGML_TYPE_F32 || !dim4(dst, ATTN_DIM, ATTN_Q_HEADS, 1, 1) ||
        dst->nb[0]!=4 || dst->nb[1]!=ATTN_DIM*4) return "output layout";
    if (q->nb[0]!=4 || k->nb[0]!=2 || v->nb[0]!=2) return "element stride";
    if (dst->src[4]) return "attention sinks";
    if (rows && (!rows->data || rows->type!=GGML_TYPE_I32 || rows->nb[0]!=4 ||
                 rows->ne[0]<1 || rows->ne[1]<1)) return "KV row map";
    const int64_t cols = rows ? rows->ne[0] : k->ne[1];
    if (mask && (!mask->data || mask->type!=GGML_TYPE_F16 || mask->nb[0]!=2 ||
                 mask->ne[0]<cols || mask->ne[1]<1 || mask->ne[2]!=1 || mask->ne[3]<1))
        return "mask layout (one shared head)";
    float op[3];
    std::memcpy(op, dst->op_params, sizeof(op));
    uint32_t scale_bits;
    std::memcpy(&scale_bits, op, sizeof(scale_bits));
    if ((scale_bits & 0x7f800000u)==0x7f800000u || op[1]!=0 || op[2]!=0)
        return "scale, ALiBi or softcap";
    return nullptr;
}

struct Staging {
    int64_t row[ATTN_MAX_TOKENS];
    float bias[ATTN_MAX_TOKENS], q[ATTN_Q_ELEMS], out[ATTN_Q_ELEMS];
    uint16_t k[ATTN_MAX_TOKENS * ATTN_KV_ROW], v[ATTN_MAX_TOKENS * ATTN_KV_ROW];
};

static const void *pack_kv(const ggml_tensor *t, const int64_t *rows, unsigned n,
                           bool consecutive, uint16_t *packed) {
    const byte *data = (const byte *)t->data;
    if (n && consecutive && t->nb[1]==ATTN_KV_ROW*2 && t->nb[2]==ATTN_DIM*2)
        return data + rows[0]*t->nb[1];
    for (unsigned i=0; i<n; ++i) {
        for (int g=0; g<ATTN_KV_HEADS; ++g) {
            std::memcpy(packed + i*ATTN_KV_ROW + g*ATTN_DIM,
                        data + rows[i]*t->nb[1] + g*t->nb[2], ATTN_DIM*2);
        }
    }
    return packed;
}

static uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec*1000000000ull + ts.tv_nsec;
}

struct Device {
    std::mutex lock;
    std::unique_ptr<Staging> work;
    std::atomic<unsigned long long> skipped{0};
    unsigned long long jobs=0, declined=0, errors=0, pack_ns=0, run_ns=0;
    unsigned long validate_every=0;
    unsigned long long checked=0, mismatches=0;
    bool enabled, trace, failed=false;
    int fd;
    Device() {
        const char *on=std::getenv("GGML_ATTN_FPGA"), *log=std::getenv("GGML_ATTN_TRACE");
        enabled = !on || std::strcmp(on, "0")!=0;
        trace = log && std::strcmp(log, "0")!=0;
        const char *verify=std::getenv("GGML_ATTN_VALIDATE");
        if (verify && *verify>='0' && *verify<='9') {
            char *end;
            errno=0;
            const unsigned long n=std::strtoul(verify,&end,10);
            if (!*end && !errno) validate_every=n;
        }
        fd = enabled ? attn_open() : -1;
        if (trace && enabled && fd<0) std::perror("attention FPGA: open " ATTN_DEVICE);
    }
    ~Device() {
        if (fd>=0) close(fd);
        if (trace || validate_every) std::fprintf(stderr, "attention FPGA: jobs=%llu shape_skips=%llu pack_declines=%llu "
                                "device_errors=%llu checked=%llu mismatches=%llu pack_ms=%.3f ioctl_ms=%.3f\n",
                                jobs, skipped.load(), declined, errors, checked, mismatches, pack_ns*1e-6, run_ns*1e-6);
    }

    bool run(const ggml_compute_params *params, ggml_tensor *dst) {
        std::lock_guard<std::mutex> guard(lock);
        if (failed) return false;
        if (!work) work.reset(new (std::nothrow) Staging);
        if (!work) { ++declined; return false; }
        Staging &s=*work;
        const uint64_t start = trace ? now_ns() : 0;
        const ggml_tensor *q=dst->src[0], *k=dst->src[1], *v=dst->src[2];
        const ggml_tensor *mask=dst->src[3], *map=dst->src[5];
        const int64_t cols = map ? map->ne[0] : k->ne[1];
        unsigned n=0;
        bool consecutive=true;
        for (int64_t i=0; i<cols; ++i) {
            float bias=0;
            if (mask) {
                ggml_fp16_t m;
                std::memcpy(&m, (const byte *)mask->data + i*2, 2);
                uint16_t bits;
                std::memcpy(&bits, &m, 2);
                if (bits==0xfc00u) continue;
                if ((bits & 0x7c00u)==0x7c00u) { ++declined; return false; }
                bias = GGML_CPU_FP16_TO_FP32(m);
            }
            int64_t row=i;
            if (map) {
                int32_t ix;
                std::memcpy(&ix, (const byte *)map->data + i*4, 4);
                if (ix<0) continue;
                row=ix;
            }
            if (row>=k->ne[1] || n==ATTN_MAX_TOKENS) { ++declined; return false; }
            if (n && row!=s.row[n-1]+1) consecutive=false;
            s.row[n]=row;
            s.bias[n++]=bias;
        }
        for (int h=0; h<ATTN_Q_HEADS; ++h)
            std::memcpy(s.q+h*ATTN_DIM, (const byte *)q->data+h*q->nb[2], ATTN_DIM*4);
        const void *keys=pack_kv(k,s.row,n,consecutive,s.k);
        const void *values=pack_kv(v,s.row,n,consecutive,s.v);
        float scale;
        std::memcpy(&scale, dst->op_params, sizeof(scale));
        const uint64_t packed = trace ? now_ns() : 0;
        const int rc=attn_run(fd,n,scale,s.q,keys,values,s.bias,s.out);
        if (trace) {
            pack_ns += packed-start;
            run_ns += now_ns()-packed;
        }
        if (rc) {
            ++errors;
            if (rc==-ETIMEDOUT || rc==-EIO || rc==-ENODEV) failed=true;
            if (errors==1) std::fprintf(stderr,"attention FPGA: %s; using CPU\n",std::strerror(-rc));
            return false;
        }
        if (trace && !jobs) std::fprintf(stderr,"attention FPGA: first job, cols=%lld active=%u\n",
                                         (long long)cols,n);
        ++jobs;
        if (validate_every && (jobs-1)%validate_every==0) {
            // Thread zero owns its own ggml scratch slice. The supplied scalar
            // helper takes no barriers and implements the original F16-KV math.
            alignas(64) float cpu[ATTN_Q_ELEMS];
            ggml_tensor ref_dst=*dst;
            ref_dst.data=cpu;
            ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params,&ref_dst,0,ATTN_Q_HEADS,0,cols,nullptr,0);
            ++checked;
            for (int i=0; i<ATTN_Q_ELEMS; ++i) {
                uint32_t cpu_bits, hw_bits;
                std::memcpy(&cpu_bits,cpu+i,4);
                std::memcpy(&hw_bits,s.out+i,4);
                if ((cpu_bits & 0x7f800000u)==0x7f800000u ||
                    (hw_bits & 0x7f800000u)==0x7f800000u ||
                    std::fabs(cpu[i]-s.out[i]) > 2e-4f + 3e-4f*std::fabs(cpu[i])) {
                    std::fprintf(stderr,"attention FPGA: validation mismatch head=%d d=%d "
                                 "cpu=%.8g hw=%.8g; returning to CPU for this process\n",
                                 i/ATTN_DIM,i%ATTN_DIM,(double)cpu[i],(double)s.out[i]);
                    ++mismatches;
                    failed=true;
                    return false;
                }
            }
        }
        std::memcpy(dst->data,s.out,sizeof(s.out)); // packed [D, Hq, 1, 1]
        return true;
    }
};

static bool try_decode(const ggml_compute_params *p, ggml_tensor *dst) {
    static Device dev;
    if (!dev.enabled || dev.fd<0) return false;
    if (const char *reason=unsupported(p,dst)) {
        if (dev.trace && p->ith==0 && dev.skipped.fetch_add(1)==0)
            std::fprintf(stderr,"attention FPGA: first shape skip: %s\n",reason);
        return false;
    }
    // Publish one decision per invocation using this graph's existing scratch.
    // The second barrier is essential: CPU fallback immediately reuses wdata.
    int done;
    if (p->ith==0) {
        done=dev.run(p,dst);
        std::memcpy(p->wdata,&done,sizeof(done));
    }
    ggml_barrier(p->threadpool);
    std::memcpy(&done,p->wdata,sizeof(done));
    ggml_barrier(p->threadpool);
    return done!=0;
}
} // namespace attn_fpga
#endif
