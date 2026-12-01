#pragma once
#include <stdint.h>
#include <string.h>
// GGML block_q3_K (110 bytes) -> eight 128-bit records (32 weights each).
static inline void pack_block(uint8_t *out,const uint8_t *w) {
    for(unsigned g=0;g<8;g++,out+=16) {
        memset(out,0,16);
        for(unsigned l=0;l<32;l++) {
            unsigned lo=(w[32+(g/4)*32+l]>>(2*(g%4)))&3;
            out[l/4]|=lo<<(2*(l%4));
            out[8+l/8]|=((w[l]>>g)&1)<<(l%8);
        }
        for(unsigned h=0;h<2;h++) {
            unsigned j=2*g+h;
            int sc=((w[96+j%8]>>(4*(j/8)))&15) |
                   (((w[104+j%4]>>(2*(j/4)))&3)<<4);
            out[12+h]=(uint8_t)(sc-32);
        }
        memcpy(out+14,w+108,2);
    }
}
