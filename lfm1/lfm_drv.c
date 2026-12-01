// SPDX-License-Identifier: GPL-2.0
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/of.h>
#include <linux/miscdevice.h>
#include <linux/dma-mapping.h>
#include <linux/capability.h>
#include <linux/uaccess.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/mm.h>
#include <linux/sizes.h>
#include "lfm_abi.h"
static unsigned arena_mb=256;
module_param(arena_mb,uint,0444);
static bool cached=true;
module_param(cached,bool,0444);
static struct device *dev;
static void __iomem *reg;
static phys_addr_t mmio;
static struct lfm_info info;
static void *weights,*inputs,*outputs;
static struct page *pages;
static atomic_t owner=ATOMIC_INIT(0);
static bool dead;
static int lfm_open(struct inode *ino,struct file *f){
    if(!capable(CAP_SYS_RAWIO)) return -EPERM;
    if(dead) return -EIO;
    return atomic_cmpxchg(&owner,0,1)?-EBUSY:0;
}
static int lfm_close(struct inode *ino,struct file *f){
    u32 ctrl;
    if(readl_poll_timeout(reg,ctrl,ctrl&4,10,5000000)){
        dead=true;
        __module_get(THIS_MODULE);
        dev_err(dev,"IP still busy; retained DMA storage until reboot\n");
    }
    atomic_set(&owner,0);
    return 0;
}
static long lfm_ioctl(struct file *f,unsigned cmd,unsigned long arg){
    struct lfm_copy c;
    size_t pitch,len,i;
    int ret=0;
    if(cmd==LFM_INFO) return copy_to_user((void __user *)arg,&info,sizeof(info))?-EFAULT:0;
    if(cmd!=LFM_COPY || !pages) return -ENOTTY;
    if(copy_from_user(&c,(void __user *)arg,sizeof(c))) return -EFAULT;
    if(!c.rows || c.rows>131072 || !c.cols || c.cols>8 || c.stride<c.rows*4) return -EINVAL;
    if(!(readl(reg)&4)) return -EBUSY;
    pitch=ALIGN(c.rows,4)*4;
    len=ALIGN(pitch*c.cols,dma_get_cache_alignment());
    dma_sync_single_for_cpu(dev,info.y,len,DMA_FROM_DEVICE);
    for(i=0;i<c.cols;i++){
        if(copy_to_user(u64_to_user_ptr(c.dst+i*c.stride),(char *)page_address(pages)+i*pitch,c.rows*4)){
            ret=-EFAULT;break;
        }
    }
    dma_sync_single_for_device(dev,info.y,len,DMA_FROM_DEVICE);
    return ret;
}
static int lfm_mmap(struct file *f,struct vm_area_struct *v){
    unsigned long n=v->vm_end-v->vm_start,sel=v->vm_pgoff;
    if(!(v->vm_flags&VM_SHARED)) return -EINVAL;
    v->vm_flags|=VM_DONTCOPY|VM_DONTDUMP;
    v->vm_pgoff=0;
    if(sel==0 && n==info.arena_bytes) return dma_mmap_coherent(dev,v,weights,info.w,n);
    if(sel==1 && n==PAGE_ALIGN(LFM_ACT_BYTES)) return dma_mmap_coherent(dev,v,inputs,info.a,n);
    if(sel==2 && !pages && n==LFM_OUT_BYTES) return dma_mmap_coherent(dev,v,outputs,info.y,n);
    if(sel==3 && n==PAGE_SIZE){
        v->vm_page_prot=pgprot_device(v->vm_page_prot);
        return remap_pfn_range(v,v->vm_start,mmio>>PAGE_SHIFT,n,v->vm_page_prot);
    }
    return -EINVAL;
}
static const struct file_operations ops={.owner=THIS_MODULE,.open=lfm_open,.release=lfm_close,.unlocked_ioctl=lfm_ioctl,.mmap=lfm_mmap};
static struct miscdevice node={.minor=MISC_DYNAMIC_MINOR,.name="lfm_gemv",.fops=&ops,.mode=0600};
static void free_buffers(void){
    if(weights) dma_free_coherent(dev,info.arena_bytes,weights,info.w);
    if(inputs) dma_free_coherent(dev,PAGE_ALIGN(LFM_ACT_BYTES),inputs,info.a);
    if(outputs) dma_free_coherent(dev,LFM_OUT_BYTES,outputs,info.y);
    if(pages) dma_free_pages(dev,LFM_OUT_BYTES,pages,info.y,DMA_FROM_DEVICE);
}
static int probe(struct platform_device *p){
    struct resource *r=platform_get_resource(p,IORESOURCE_MEM,0);
    dma_addr_t dma;
    int ret;
    if(!r || !IS_ALIGNED(r->start,PAGE_SIZE)||resource_size(r)<PAGE_SIZE||arena_mb<1||arena_mb>768) return -EINVAL;
    dev=&p->dev; mmio=r->start; reg=devm_ioremap_resource(dev,r);
    if(IS_ERR(reg)) return PTR_ERR(reg);
    if(!dev->dma_mask) dev->dma_mask=&dev->coherent_dma_mask;
    ret=dma_set_mask_and_coherent(dev,DMA_BIT_MASK(32)); if(ret) return ret;
    if(!(readl(reg)&4)) return -EBUSY;
    writel(0,reg+4); writel(0,reg+8);
    info.version=LFM_VERSION; info.arena_bytes=arena_mb*SZ_1M;
    weights=dma_alloc_coherent(dev,info.arena_bytes,&dma,GFP_KERNEL);
    if(!weights) return -ENOMEM;
    info.w=dma;
    inputs=dma_alloc_coherent(dev,PAGE_ALIGN(LFM_ACT_BYTES),&dma,GFP_KERNEL);
    if(!inputs){ret=-ENOMEM;goto fail;}
    info.a=dma;
    if(cached) pages=dma_alloc_pages(dev,LFM_OUT_BYTES,&dma,DMA_FROM_DEVICE,GFP_KERNEL);
    if(!pages) outputs=dma_alloc_coherent(dev,LFM_OUT_BYTES,&dma,GFP_KERNEL);
    if(!outputs&&!pages){ret=-ENOMEM;goto fail;}
    info.y=dma;info.cached=!!pages;
    if(pages) dma_sync_single_for_device(dev,info.y,LFM_OUT_BYTES,DMA_FROM_DEVICE);
    node.parent=dev;
    ret=misc_register(&node); if(!ret) return 0;
fail:
    free_buffers();return ret;
}
static const struct of_device_id ids[]={{.compatible="ece382m,gemv"},{.compatible="ece382m,dotprod"},{}};
MODULE_DEVICE_TABLE(of,ids);
static struct platform_driver drv={.driver={.name="lfm-hp1",.of_match_table=ids,.suppress_bind_attrs=true}};
static int __init init_lfm(void){return platform_driver_probe(&drv,probe);}
static void __exit exit_lfm(void){misc_deregister(&node);free_buffers();platform_driver_unregister(&drv);}
module_init(init_lfm);module_exit(exit_lfm);MODULE_LICENSE("GPL");
