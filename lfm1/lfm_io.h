#ifndef LFM_IO_H
#define LFM_IO_H
#include "lfm_abi.h"
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <time.h>
struct lfm_io { int fd; struct lfm_info info; uint8_t *w,*a,*y;volatile uint32_t *regs; };
static inline double lfm_time(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static inline void lfm_barrier(void){
#ifdef __aarch64__
    __asm__ volatile("dsb sy":::"memory");
#else
    __sync_synchronize();
#endif
}
static inline void lfm_close_io(struct lfm_io *io){
    if(io->regs && io->regs!=MAP_FAILED)munmap((void *)io->regs,sysconf(_SC_PAGESIZE));
    if(io->y && io->y!=MAP_FAILED)munmap(io->y,LFM_OUT_BYTES);
    if(io->a && io->a!=MAP_FAILED)munmap(io->a,LFM_ACT_BYTES);
    if(io->w && io->w!=MAP_FAILED)munmap(io->w,io->info.arena_bytes);
    if(io->fd>=0) close(io->fd);
}
static inline int lfm_open_io(struct lfm_io *io){
    long page=sysconf(_SC_PAGESIZE);
    memset(io,0,sizeof(*io));io->fd=open("/dev/lfm_gemv",O_RDWR|O_CLOEXEC);
    if(io->fd<0)return -1;
    if(ioctl(io->fd,LFM_INFO,&io->info)||io->info.version!=LFM_VERSION)goto fail;
    io->w=mmap(NULL,io->info.arena_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,io->fd,0);
    io->a=mmap(NULL,LFM_ACT_BYTES,PROT_READ|PROT_WRITE,MAP_SHARED,io->fd,page);
    if(!io->info.cached)io->y=mmap(NULL,LFM_OUT_BYTES,PROT_READ,MAP_SHARED,io->fd,2*page);
    io->regs=mmap(NULL,page,PROT_READ|PROT_WRITE,MAP_SHARED,io->fd,3*page);
    if(io->w==MAP_FAILED||io->a==MAP_FAILED||io->y==MAP_FAILED||io->regs==MAP_FAILED)goto fail;
    return 0;
fail: lfm_close_io(io);io->fd=-1;return -1;
}
static inline void lfm_addr(volatile uint32_t *r,unsigned byte,uint64_t addr){
    r[byte/4]=(uint32_t)addr;r[byte/4+1]=(uint32_t)(addr>>32);
}
static inline int lfm_start(struct lfm_io *io,uint32_t off,unsigned slot,unsigned nb,unsigned rows,unsigned cols){
    volatile uint32_t *r=io->regs;
    if(!(r[0]&4))return -1;
    lfm_addr(r,0x10,io->info.w+off);lfm_addr(r,0x20,io->info.a+slot*LFM_SLOT);lfm_addr(r,0x30,io->info.y);
    r[0x40/4]=nb;r[0x48/4]=rows;r[0x50/4]=cols;lfm_barrier();r[0]=1;lfm_barrier();return 0;
}
static inline int lfm_wait(struct lfm_io *io){
    double limit=lfm_time()+5;
    for(unsigned spin=0;!(io->regs[0]&2);spin++)
        if(!(spin&1023) && lfm_time()>limit){errno=ETIMEDOUT;return -1;}
    lfm_barrier();
    return io->regs[0x58/4]==1?0:-1;
}
static inline int lfm_read_result(struct lfm_io *io,unsigned rows,unsigned cols,void *dst,size_t stride){
    if(io->info.cached){
        struct lfm_copy c={(uintptr_t)dst,stride,rows,cols};
        return ioctl(io->fd,LFM_COPY,&c);
    }
    size_t pitch=((rows+3)&~3u)*4;
    for(unsigned c=0;c<cols;c++)memcpy((char *)dst+c*stride,io->y+c*pitch,rows*4);
    return 0;
}
static inline int lfm_finish(struct lfm_io *io,unsigned rows,unsigned cols,void *dst,size_t stride){
    if(lfm_wait(io))return -1;
    return lfm_read_result(io,rows,cols,dst,stride);
}
#endif
