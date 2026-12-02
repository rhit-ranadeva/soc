// SPDX-License-Identifier: GPL-2.0
/*
 * attn_drv.c - driver of the attention IP (HLS block attn_q).  Creates /dev/gemv_attn.
 *
 * Like the GEMV driver it does only what user space cannot: it allocates physically contiguous DMA windows and
 * lets user space map them together with the IP's register page.  A job (one layer, one query token) is started
 * and polled from user space: write registers, ap_start, poll ap_done.  No system call per job.
 *
 *   register page   mmap sel 0  (device memory)
 *   query window    mmap sel 1  (write combining; the IP reads it)
 *   result window   mmap sel 2  (cached; invalidate with "dc civac" in user space, or ATTN_IOC_SYNC_OUT)
 *   KV windows      ATTN_IOC_KV_ALLOC allocates one (contiguous, write combining), mmap sel 16 + index.
 *                   llama.cpp places its KV cache there so the IP can read it where the CPU wrote it.
 *
 * Module parameter kv_max_mib: largest KV window request accepted (default 400).
 */
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/sizes.h>
#include <linux/uaccess.h>
#include "attn_uapi.h"

#define DEVICE_NAME "gemv_attn"
#define REGS_PAGE 4096

static unsigned int kv_max_mib = 400;
module_param(kv_max_mib, uint, 0444);
MODULE_PARM_DESC(kv_max_mib, "largest KV window accepted in MiB");

struct kv_window {
    void *cpu;
    dma_addr_t dma;
    size_t size;
};

struct attn_device {
    struct device *dev;
    void __iomem *regs;
    resource_size_t regs_phys, regs_size;
    struct miscdevice misc;
    struct mutex lock;
    bool opened, stuck;
    void *q;
    dma_addr_t q_dma;
    struct page *out_page;
    dma_addr_t out_dma;
    struct kv_window kv[ATTN_MAX_KV_WINDOWS];
    unsigned kvs;
};

static struct attn_device *dev_g;

static void write_address(struct attn_device *g, unsigned reg, dma_addr_t a)
{
    writel(lower_32_bits(a), g->regs + reg);
    writel(upper_32_bits(a), g->regs + reg + 4);
}

static bool idle(struct attn_device *g)
{
    return readl(g->regs + ATTN_R_CTRL) & 4;
}

static void free_kv(struct attn_device *g)
{
    unsigned i;

    for (i = 0; i < g->kvs; ++i)
        if (g->kv[i].cpu)
            dma_free_attrs(g->dev, g->kv[i].size, g->kv[i].cpu, g->kv[i].dma, DMA_ATTR_WRITE_COMBINE);
    memset(g->kv, 0, sizeof(g->kv));
    g->kvs = 0;
}

static long attn_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
    struct attn_device *g = f->private_data;
    void __user *u = (void __user *)arg;
    long rc = 0;

    mutex_lock(&g->lock);
    switch (cmd) {
    case ATTN_IOC_INFO: {
        struct attn_info i = {
            .q_dma = g->q_dma, .out_dma = g->out_dma, .q_size = PAGE_SIZE, .out_size = 2 * PAGE_SIZE,
            .regs_size = min_t(resource_size_t, g->regs_size, REGS_PAGE), .version = ATTN_UAPI_VERSION,
            .out_cached = 1,
        };

        rc = copy_to_user(u, &i, sizeof(i)) ? -EFAULT : 0;
        break;
    }
    case ATTN_IOC_KV_ALLOC: {
        struct attn_kv_alloc a;
        size_t size;
        struct kv_window *w;

        if (copy_from_user(&a, u, sizeof(a))) {
            rc = -EFAULT;
            break;
        }
        size = PAGE_ALIGN(a.size);
        if (!a.size || size > ((size_t)min(kv_max_mib, 1024u) << 20) || g->kvs >= ATTN_MAX_KV_WINDOWS) {
            rc = -EINVAL;
            break;
        }
        w = &g->kv[g->kvs];
        w->cpu = dma_alloc_attrs(g->dev, size, &w->dma, GFP_KERNEL | __GFP_NOWARN, DMA_ATTR_WRITE_COMBINE);
        if (!w->cpu) {
            rc = -ENOMEM;
            break;
        }
        w->size = size;
        a.index = g->kvs++;
        a.dma = w->dma;
        a.size = size;
        a.reserved = 0;
        rc = copy_to_user(u, &a, sizeof(a)) ? -EFAULT : 0;
        break;
    }
    case ATTN_IOC_SYNC_OUT: {
        struct attn_sync s;

        if (copy_from_user(&s, u, sizeof(s))) {
            rc = -EFAULT;
        } else if (s.offset > 2 * PAGE_SIZE || s.len > 2 * PAGE_SIZE - s.offset) {
            rc = -EINVAL;
        } else {
            dma_sync_single_range_for_cpu(g->dev, g->out_dma, s.offset, s.len, DMA_FROM_DEVICE);
        }
        break;
    }
    default:
        rc = -ENOTTY;
    }
    mutex_unlock(&g->lock);
    return rc;
}

static int attn_mmap(struct file *f, struct vm_area_struct *vma)
{
    struct attn_device *g = f->private_data;
    size_t len = vma->vm_end - vma->vm_start;
    unsigned long sel = vma->vm_pgoff;

    vma->vm_pgoff = 0;
    if (sel == ATTN_MMAP_REGS) {
        if (len > REGS_PAGE || len > g->regs_size)
            return -EINVAL;
        return remap_pfn_range(vma, vma->vm_start, g->regs_phys >> PAGE_SHIFT, len,
                               pgprot_noncached(vma->vm_page_prot));
    }
    if (sel == ATTN_MMAP_Q) {
        if (len > PAGE_SIZE)
            return -EINVAL;
        return dma_mmap_coherent(g->dev, vma, g->q, g->q_dma, len);
    }
    if (sel == ATTN_MMAP_OUT) {
        if (len > 2 * PAGE_SIZE)
            return -EINVAL;
        return remap_pfn_range(vma, vma->vm_start, page_to_pfn(g->out_page), len, vma->vm_page_prot);
    }
    if (sel >= ATTN_MMAP_KV0 && sel < ATTN_MMAP_KV0 + g->kvs) {
        struct kv_window *w = &g->kv[sel - ATTN_MMAP_KV0];

        if (len > w->size)
            return -EINVAL;
        return dma_mmap_attrs(g->dev, vma, w->cpu, w->dma, len, DMA_ATTR_WRITE_COMBINE);
    }
    return -EINVAL;
}

static int attn_open(struct inode *inode, struct file *f)
{
    struct attn_device *g = dev_g;
    int rc = 0;

    mutex_lock(&g->lock);
    if (g->opened || g->stuck) {
        rc = -EBUSY;
    } else {
        g->opened = true;
        f->private_data = g;
    }
    mutex_unlock(&g->lock);
    return rc;
}

static int attn_close(struct inode *inode, struct file *f)
{
    struct attn_device *g = f->private_data;
    int i;

    mutex_lock(&g->lock);
    for (i = 0; i < 300 && !idle(g); ++i)
        msleep(1);
    if (!idle(g)) {
        g->stuck = true;
        __module_get(THIS_MODULE);
        dev_err(g->dev, "closed while a job was running: DMA windows stay allocated until reboot\n");
    } else {
        free_kv(g);
    }
    g->opened = false;
    mutex_unlock(&g->lock);
    return 0;
}

static const struct file_operations attn_fops = {
    .owner = THIS_MODULE,
    .open = attn_open,
    .release = attn_close,
    .unlocked_ioctl = attn_ioctl,
    .mmap = attn_mmap,
    .llseek = no_llseek,
};

static void free_out(void *p)
{
    struct attn_device *g = p;

    if (!g->stuck)
        dma_free_pages(g->dev, 2 * PAGE_SIZE, g->out_page, g->out_dma, DMA_FROM_DEVICE);
}

static int attn_probe(struct platform_device *p)
{
    struct resource *res = platform_get_resource(p, IORESOURCE_MEM, 0);
    struct attn_device *g;
    u32 ctrl;
    int rc;

    if (PAGE_SIZE != 4096 || !res || resource_size(res) < ATTN_R_STATUS + 8)
        return -EINVAL;
    g = devm_kzalloc(&p->dev, sizeof(*g), GFP_KERNEL);
    if (!g)
        return -ENOMEM;
    g->dev = &p->dev;
    mutex_init(&g->lock);
    g->regs = devm_platform_ioremap_resource(p, 0);
    if (IS_ERR(g->regs))
        return PTR_ERR(g->regs);
    g->regs_phys = res->start;
    g->regs_size = resource_size(res);
    rc = readl_poll_timeout(g->regs + ATTN_R_CTRL, ctrl, ctrl & 4, 1, 10000);
    if (rc)
        return dev_err_probe(g->dev, rc, "attention IP is not idle (wrong bitstream?)\n");
    if (!p->dev.dma_mask)
        p->dev.dma_mask = &p->dev.coherent_dma_mask;
    rc = dma_set_mask_and_coherent(g->dev, DMA_BIT_MASK(31));
    if (rc)
        return rc;
    g->q = dmam_alloc_coherent(g->dev, PAGE_SIZE, &g->q_dma, GFP_KERNEL);
    g->out_page = dma_alloc_pages(g->dev, 2 * PAGE_SIZE, &g->out_dma, DMA_FROM_DEVICE, GFP_KERNEL);
    if (!g->q || !g->out_page)
        return -ENOMEM;
    rc = devm_add_action_or_reset(g->dev, free_out, g);
    if (rc)
        return rc;
    write_address(g, ATTN_R_Q, g->q_dma);
    write_address(g, ATTN_R_OUT, g->out_dma);
    g->misc = (struct miscdevice) {
        .minor = MISC_DYNAMIC_MINOR, .name = DEVICE_NAME, .fops = &attn_fops, .parent = g->dev, .mode = 0666,
    };
    dev_g = g;
    platform_set_drvdata(p, g);
    rc = misc_register(&g->misc);
    if (!rc)
        dev_info(g->dev, "/dev/%s ready: query window 0x%llx, result window 0x%llx\n", DEVICE_NAME,
                 (unsigned long long)g->q_dma, (unsigned long long)g->out_dma);
    return rc;
}

static int attn_remove(struct platform_device *p)
{
    struct attn_device *g = platform_get_drvdata(p);

    misc_deregister(&g->misc);
    if (!g->stuck)
        free_kv(g);
    return 0;
}

static const struct of_device_id attn_match[] = {
    { .compatible = "ultra96,attn-q" },
    {}
};
MODULE_DEVICE_TABLE(of, attn_match);

struct platform_driver attn_driver = {
    .probe = attn_probe,
    .remove = attn_remove,
    .driver = { .name = DEVICE_NAME, .of_match_table = attn_match, .suppress_bind_attrs = true },
};
#ifndef WITH_ATTN               /* standalone module; in the combined module fpga_drv.c registers both drivers */
module_platform_driver(attn_driver);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Attention accelerator driver (user space polling)");
#endif
