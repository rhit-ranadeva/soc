#include "attn_decode.h"
#include "test_vectors.h"

static attn_vectors x;
int main(int argc, char **argv) {
    const bool rtl=argc>1 && !strcmp(argv[1],"--cosim");
    for (unsigned i=0; i<ATTN_CASE_COUNT; ++i) {
        const attn_case &c=attn_cases[i];
        if (rtl && (c.n>32 || c.n==0)) continue;
        generate(&x,&c);
        uint32_t status=0;
        attn_decode(x.q,x.k,x.v,x.bias,x.out,c.n,c.scale,&status);
        if (status!=ATTN_SUCCESS || !check_output(&x,&c)) return 1;
    }
    if (!rtl) {
        uint32_t status=ATTN_SUCCESS;
        for (unsigned i=0; i<ATTN_Q_ELEMS; ++i) x.out[i]=42;
        attn_decode(x.q,x.k,x.v,x.bias,x.out,ATTN_MAX_TOKENS+1,0.125f,&status);
        if (status==ATTN_SUCCESS) return 1;
        for (unsigned i=0; i<ATTN_Q_ELEMS; ++i) if (x.out[i]!=42) return 1;
        puts("PASS  over-capacity rejected; output preserved");
    }
    return 0;
}
