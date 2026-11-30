/* A ggml-shaped host harness. Linker wrappers replace the device boundary.
 * The real HAL serializes the job, a fake driver copies the payload, and the
 * real HLS C++ top computes the result. The board app covers actual MMIO. */
#include <atomic>
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <pthread.h>
#include "attn_fpga_hal.h"
#include "attn_decode.h"
#include "test_vectors.h"

typedef uint16_t ggml_fp16_t;
enum ggml_type { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I32, GGML_TYPE_Q8_0 };
struct ggml_tensor {
    ggml_type type;
    int64_t ne[4]; size_t nb[4];
    void *data; ggml_tensor *src[6]; int32_t op_params[16];
};
struct ggml_compute_params {
    int ith, nth; size_t wsize; void *wdata; pthread_barrier_t *threadpool; bool use_ref;
};
static void ggml_barrier(pthread_barrier_t *pool) { pthread_barrier_wait(pool); }
static float GGML_CPU_FP16_TO_FP32(ggml_fp16_t m) { return (float)half_ref(m); }
struct ggml_type_traits_cpu { ggml_type vec_dot_type; };
static ggml_type_traits_cpu trait={GGML_TYPE_F32};
static ggml_type_traits_cpu *ggml_get_type_traits_cpu(ggml_type) { return &trait; }
// The on-target checker calls ggml's original one-chunk implementation. This
// fixture supplies an independent two-pass implementation over the mock tensors.
static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(const ggml_compute_params *,
        ggml_tensor *dst, int h0, int h1, int64_t t0, int64_t t1, float *, int64_t) {
    const auto *qt=dst->src[0], *kt=dst->src[1], *vt=dst->src[2];
    const auto *mt=dst->src[3], *map=dst->src[5];
    float scale;
    memcpy(&scale,dst->op_params,4);
    for (int h=h0; h<h1; ++h) {
        const char *qh=(const char *)qt->data+h*qt->nb[2];
        const auto *q=(const float *)qh;
        const int g=h/ATTN_GROUP;
        std::vector<double> scores(t1-t0,-INFINITY);
        double mx=-INFINITY, den=0, weighted[ATTN_DIM]={};
        for (int64_t t=t0; t<t1; ++t) {
            int64_t row=map ? ((const int32_t *)map->data)[t] : t;
            double b=mt ? half_ref(((const uint16_t *)mt->data)[t]) : 0;
            if (row<0 || b==-INFINITY) continue;
            const char *key=(const char *)kt->data+row*kt->nb[1]+g*kt->nb[2];
            double dot=0;
            for (int d=0; d<ATTN_DIM; ++d) {
                uint16_t bits;
                memcpy(&bits,key+2*d,2);
                dot+=q[d]*half_ref(bits);
            }
            scores[t-t0]=dot*scale+b;
            if (scores[t-t0]>mx) mx=scores[t-t0];
        }
        for (int64_t t=t0; t<t1; ++t) {
            if (scores[t-t0]==-INFINITY) continue;
            int64_t row=map ? ((const int32_t *)map->data)[t] : t;
            const char *val=(const char *)vt->data+row*vt->nb[1]+g*vt->nb[2];
            const double weight=exp(scores[t-t0]-mx);
            den+=weight;
            for (int d=0; d<ATTN_DIM; ++d) {
                uint16_t bits;
                memcpy(&bits,val+2*d,2);
                weighted[d]+=weight*half_ref(bits);
            }
        }
        for (int d=0; d<ATTN_DIM; ++d)
            ((float *)dst->data)[h*ATTN_DIM+d]=den ? (float)(weighted[d]/den) : 0;
    }
}
#include "attn_ggml.hpp"

static unsigned jobs, active;
static int injected_errno;
static bool corrupt_output;
static attn_vectors wire, physical, logical;
extern "C" int __wrap_open(const char *path, int, ...) {
    assert(strcmp(path,ATTN_DEVICE)==0);
    return openat(AT_FDCWD,"/dev/null",O_RDWR);
}
extern "C" int __wrap_ioctl(int, unsigned long cmd, ...) {
    assert(cmd==ATTN_RUN);
    va_list ap;
    va_start(ap,cmd);
    const attn_job *j=va_arg(ap,attn_job *);
    va_end(ap);
    assert(j->version==ATTN_ABI_VERSION && j->tokens<=ATTN_MAX_TOKENS && j->reserved==0);
    ++jobs; active=j->tokens;
    if (injected_errno) { errno=injected_errno; return -1; }
    memcpy(wire.q,(void *)(uintptr_t)j->q,sizeof(wire.q));
    memcpy(wire.k,(void *)(uintptr_t)j->k,active*ATTN_KV_ROW*2);
    memcpy(wire.v,(void *)(uintptr_t)j->v,active*ATTN_KV_ROW*2);
    memcpy(wire.bias,(void *)(uintptr_t)j->bias,active*4);
    uint32_t status=0;
    float scale;
    memcpy(&scale,&j->scale_bits,4);
    attn_decode(wire.q,wire.k,wire.v,wire.bias,wire.out,active,scale,&status);
    assert(status==ATTN_SUCCESS);
    if (corrupt_output) wire.out[17]+=1;
    memcpy((void *)(uintptr_t)j->out,wire.out,sizeof(wire.out));
    return 0;
}

static ggml_tensor tensor(ggml_type type, void *p, int d0, int d1, int d2, int elem) {
    ggml_tensor t={};
    t.type=type; t.data=p;
    t.ne[0]=d0; t.ne[1]=d1; t.ne[2]=d2; t.ne[3]=1;
    t.nb[0]=elem; t.nb[1]=d0*elem; t.nb[2]=t.nb[1]*d1; t.nb[3]=t.nb[2]*d2;
    return t;
}
static void invoke(ggml_tensor &dst, bool expected, int nth=4, bool reference=false) {
    std::vector<std::thread> workers;
    pthread_barrier_t pool;
    assert(!pthread_barrier_init(&pool,nullptr,nth));
    unsigned char scratch[64]={};
    std::atomic<int> answers(0);
    for (int ith=0; ith<nth; ++ith) workers.emplace_back([&,ith] {
        ggml_compute_params p={ith,nth,sizeof(scratch),scratch,&pool,reference};
        const bool result=attn_fpga::try_decode(&p,&dst);
        if (!result && ith==0) memset(scratch,0x42,sizeof(scratch)); // immediate CPU reuse
        if (result==expected) ++answers;
    });
    for (auto &w:workers) w.join();
    pthread_barrier_destroy(&pool);
    assert(answers==nth);
}

int main(int argc, char **) {
    setenv("GGML_ATTN_VALIDATE","1",1);
    setenv("GGML_ATTN_FPGA","1",1);
    setenv("GGML_ATTN_TRACE","1",1);
    const unsigned rows=23;
    attn_case c={"gathered GQA",rows,RANDOM_DATA,0.125f};
    generate(&physical,&c);
    std::vector<float> q(ATTN_Q_HEADS*(ATTN_DIM+3)), out(ATTN_Q_ELEMS);
    std::vector<uint8_t> kbuf(rows*(ATTN_KV_ROW*2+16));
    std::vector<uint8_t> vbuf(ATTN_KV_HEADS*rows*(ATTN_DIM*2+8));
    ggml_tensor qt=tensor(GGML_TYPE_F32,q.data(),ATTN_DIM,1,ATTN_Q_HEADS,4);
    qt.nb[2]=(ATTN_DIM+3)*4;
    ggml_tensor kt=tensor(GGML_TYPE_F16,kbuf.data(),ATTN_DIM,rows,ATTN_KV_HEADS,2);
    kt.nb[1]=ATTN_KV_ROW*2+16; kt.nb[2]=ATTN_DIM*2;
    ggml_tensor vt=tensor(GGML_TYPE_F16,vbuf.data(),ATTN_DIM,rows,ATTN_KV_HEADS,2);
    vt.nb[1]=ATTN_DIM*2+8; vt.nb[2]=rows*vt.nb[1];
    for (int h=0; h<ATTN_Q_HEADS; ++h)
        memcpy(q.data()+h*(ATTN_DIM+3),physical.q+h*ATTN_DIM,ATTN_DIM*4);
    memcpy(logical.q,physical.q,sizeof(logical.q));
    for (unsigned t=0; t<rows; ++t) for (int g=0; g<ATTN_KV_HEADS; ++g) {
        size_t src=(t*ATTN_KV_ROW+g*ATTN_DIM)/4;
        memcpy(kbuf.data()+t*kt.nb[1]+g*kt.nb[2],physical.k+src,ATTN_DIM*2);
        memcpy(vbuf.data()+t*vt.nb[1]+g*vt.nb[2],physical.v+src,ATTN_DIM*2);
    }
    const int32_t indices[]={3,-1,7,3,21,17,12,8,1,2};
    uint16_t bias[]={0,0,0xfc00,0x3800,0xbc00,0,0x3400,0,0,0};
    unsigned cols=sizeof(indices)/sizeof(indices[0]);
    ggml_tensor map=tensor(GGML_TYPE_I32,(void *)indices,cols,1,1,4);
    ggml_tensor mask=tensor(GGML_TYPE_F16,bias,cols,1,1,2);
    ggml_tensor dst=tensor(GGML_TYPE_F32,out.data(),ATTN_DIM,ATTN_Q_HEADS,1,4);
    dst.src[0]=&qt; dst.src[1]=&kt; dst.src[2]=&vt; dst.src[3]=&mask; dst.src[5]=&map;
    memcpy(dst.op_params,&c.scale,4);
    c.n=cols;
    for (unsigned i=0; i<cols; ++i) {
        logical.bias[i]=indices[i]<0 ? -INFINITY : (float)half_ref(bias[i]);
        unsigned t=indices[i]<0 ? 0 : indices[i];
        memcpy(logical.k+i*ATTN_KV_ROW/4,physical.k+t*ATTN_KV_ROW/4,ATTN_KV_ROW*2);
        memcpy(logical.v+i*ATTN_KV_ROW/4,physical.v+t*ATTN_KV_ROW/4,ATTN_KV_ROW*2);
    }
    if (argc>1) {
        corrupt_output=true;
        invoke(dst,false);
        assert(jobs==1);
        corrupt_output=false;
        invoke(dst,false);
        assert(jobs==1);
        puts("PASS  incorrect hardware output detected before commit");
        return 0;
    }
    invoke(dst,true); assert(jobs==1 && active==8);
    memcpy(logical.out,out.data(),sizeof(logical.out)); assert(check_output(&logical,&c));
    for (auto &b:bias) b=0xfc00;
    invoke(dst,true,1); assert(active==0);
    for (auto f:out) assert(f==0);
    dst.src[5]=dst.src[3]=nullptr;
    kt.data=physical.k; vt.data=physical.v;
    kt.nb[1]=vt.nb[1]=ATTN_KV_ROW*2; kt.nb[2]=vt.nb[2]=ATTN_DIM*2;
    c.name="contiguous K/V"; c.n=rows;
    for (unsigned i=0; i<rows; ++i) physical.bias[i]=0;
    invoke(dst,true); assert(active==rows);
    memcpy(physical.out,out.data(),sizeof(physical.out)); assert(check_output(&physical,&c));
    unsigned before=jobs;
    invoke(dst,false,4,true);
    qt.ne[1]=16; invoke(dst,false); qt.ne[1]=1;
    vt.type=GGML_TYPE_Q8_0; invoke(dst,false); vt.type=GGML_TYPE_F16;
    dst.src[4]=&qt; invoke(dst,false); dst.src[4]=nullptr;
    trait.vec_dot_type=GGML_TYPE_F16; invoke(dst,false); trait.vec_dot_type=GGML_TYPE_F32;
    kt.ne[1]=vt.ne[1]=ATTN_MAX_TOKENS+1;
    invoke(dst,false); kt.ne[1]=vt.ne[1]=rows;
    assert(jobs==before);
    for (auto &f:out) f=123.0f;
    injected_errno=EBUSY;
    for (int i=0; i<12; ++i) invoke(dst,false);
    assert(jobs==before+12);
    for (auto f:out) assert(f==123.0f);
    injected_errno=0; invoke(dst,true);
    injected_errno=ETIMEDOUT; invoke(dst,false);
    before=jobs; injected_errno=0; invoke(dst,false); assert(jobs==before);
    puts("PASS  thread consensus, CPU fallback, retry, timeout, row packing and layout guards");
}
