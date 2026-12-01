#include "lfm_io.h"
#include "vectors.h"
#include <stdio.h>
int main(void){
    struct lfm_io io;
    const unsigned rows=3073,nb=4,reps=10;
    size_t bytes=(size_t)rows*nb*128;
    if(lfm_open_io(&io)){perror("open/map lfm_gemv");return 1;}
    if(bytes>io.info.arena_bytes)return 1;
    uint8_t *native=malloc(rows*nb*110),*packed=malloc(bytes);
    float *out=malloc(rows*8*sizeof(float));
    if(!native||!packed||!out)return 1;
    make_weights(native,rows*nb);
    for(unsigned i=0;i<rows*nb;i++)pack_block(packed+i*128,native+i*110);
    memcpy(io.w,packed,bytes);
    printf("arena %u MiB, cached results %u\n",io.info.arena_bytes>>20,io.info.cached);
    for(unsigned n=1;n<=8;n++){
        for(unsigned c=0;c<n;c++)make_acts(io.a+c*LFM_STRIDE,nb,97+c);
        double start=lfm_time(),copy=0;
        for(unsigned i=0;i<reps;i++){
            if(lfm_start(&io,0,0,nb,rows,n))return 1;
            if(lfm_wait(&io)){perror("wait");return 1;}
            double t=lfm_time();
            if(lfm_read_result(&io,rows,n,out,rows*4)){perror("result");return 1;}
            copy+=lfm_time()-t;
        }
        double dt=(lfm_time()-start)/reps;
        for(unsigned c=0;c<n;c++)for(unsigned r=0;r<rows;r++)
            if(!matches(out[c*rows+r],oracle(native+r*nb*110,io.a+c*LFM_STRIDE,nb))){
                fprintf(stderr,"mismatch col %u row %u\n",c,r);return 1;
            }
        printf("PASS %u columns, %.3f ms/job, %.2f GB/s packed weights including polling and copy\n",n,dt*1000,bytes/dt/1e9);
        printf("  result transfer %.2f us, %.2f GB/s (including cache sync in cached mode)\n",copy*1e6/reps,rows*n*4.0*reps/copy/1e9);
    }
    lfm_close_io(&io);free(out);free(packed);free(native);return 0;
}
