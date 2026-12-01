#pragma once
#include "pack.h"
#include <math.h>
#include <stdlib.h>
// Native GGML inputs and scalar oracle, independent of the AXI packing.
static unsigned noise(unsigned *s){*s=*s*1664525u+1013904223u;return *s>>24;}
static void make_weights(uint8_t *w,unsigned n){
    unsigned s=318;
    for(unsigned b=0;b<n;b++,w+=110){
        for(unsigned j=0;j<108;j++)w[j]=noise(&s);
        uint16_t h=0x1800+(noise(&s)<<2)+(b%2?0x8000:0);
        memcpy(w+108,&h,2);
    }
}
static void make_acts(uint8_t *a,unsigned nb,unsigned seed){
    for(unsigned b=0;b<nb;b++,a+=292){
        float d=((int)noise(&seed)-128)*0.00013f;
        memcpy(a,&d,4);
        for(unsigned i=0;i<256;i++)a[4+i]=noise(&seed);
        memset(a+260,0,32);
    }
}
static float oracle(const uint8_t *w,const uint8_t *a,unsigned nb){
    double total=0;
    for(unsigned b=0;b<nb;b++,w+=110,a+=292){
        unsigned h=w[108]+256u*w[109];
        double dw=ldexp((h&1023)+1024,(int)((h>>10)&31)-25)*(h&32768?-1:1);
        float dx;memcpy(&dx,a,4);
        int sum=0;
        for(int j=0;j<256;j++){
            int g=j/16;
            int scale=((w[96+g%8]>>(g<8?0:4))&15)+16*((w[104+g%4]>>(2*(g/4)))&3)-32;
            int q=((w[32+32*(j/128)+j%32]>>(2*((j/32)%4)))&3)-4*!(w[j%32]&(1<<(j/32)));
            sum+=scale*q*(int8_t)a[4+j];
        }
        total+=dw*dx*sum;
    }
    return (float)total;
}
static int matches(float x,float ref){return isfinite(x)&&fabs(x-ref)<=0.002+0.0005*fabs(ref);}
