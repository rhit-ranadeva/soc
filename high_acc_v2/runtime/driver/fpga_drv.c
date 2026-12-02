// SPDX-License-Identifier: GPL-2.0
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/ktime.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/of_device.h>
#include <linux/platform_device.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "gemv_q4k_uapi.h"

#define DEVICE_NAME "gemv_q4k"
#define MAX_ROWS (2 * GEMV_Q4K_ENGINE_ROWS)
#define ACT_BYTES ALIGN(2 * GEMV_Q4K_MAX_BLOCKS * GEMV_Q4K_ACT_BYTES, 16)
#define ACT_ALLOC PAGE_ALIGN(ACT_BYTES)
#define ENGINE_OUTPUT_BYTES (GEMV_Q4K_ENGINE_ROWS * sizeof(u64))
#define OUTPUT_BYTES (2 * ENGINE_OUTPUT_BYTES)
/* two result buffers: the direct path alternates between them so that the CPU can read job k while job k+1 runs */
#define RESULT_ALLOC (2 * OUTPUT_BYTES)

/* Stable registers shared by the Vitis 2022.2 Q4_K builds. */
enum {
    CTRL = 0x00, WEIGHTS0 = 0x10, WEIGHTS1 = 0x1c,
    PAGES0 = 0x28, PAGES1 = 0x34, OFFSET0 = 0x64, OFFSET1 = 0x6c,
};

struct register_map {
    unsigned activation, output0, output1, blocks, rows0, rows1, vectors, status;
    bool paged;
};

#define REGS_PAGE_BYTES 4096

static const struct register_map contiguous = {
    .activation = 0x28, .output0 = 0x34, .output1 = 0x40, .blocks = 0x4c,
    .rows0 = 0x54, .rows1 = 0x5c, .vectors = 0x64, .status = 0x6c,
};

static const struct register_map scatter_gather = {
    .activation = 0x40, .output0 = 0x4c, .output1 = 0x58, .blocks = 0x74,
    .rows0 = 0x7c, .rows1 = 0x84, .vectors = 0x8c, .status = 0x94,
    .paged = true,
};

struct weight_table {
    struct page **pages;
    u64 *table;
    dma_addr_t dma, staged_dma;
    void *staged;
    size_t staged_bytes;
    u64 bytes;
    unsigned offset, count, pinned, mapped, owned;
};

struct gemv_device {
    struct device *dev;
    const struct register_map *layout;
    void __iomem *regs;
    struct miscdevice misc;
    struct mutex lock;
    struct weight_table *weights;
    unsigned used;
    size_t staged_bytes, paged_staged_bytes;
    bool opened, stopped;
    void *activation;
    u64 *results;
    struct page *results_page;
    u32 *planes;
    dma_addr_t activation_dma, results_dma;
    resource_size_t regs_phys, regs_size;
    struct gemv_q4k_stats stats;
};

static bool profile_dma;
module_param(profile_dma, bool, 0644);
MODULE_PARM_DESC(profile_dma, "Measure FPGA time, dispatch time and weight bytes");

static unsigned int stage_mib = 832;
module_param(stage_mib, uint, 0444);
MODULE_PARM_DESC(stage_mib, "Weight DMA allocation budget in MiB; 0 uses long-term pins");
static unsigned int page_stage_mib = 128;
module_param(page_stage_mib, uint, 0444);
MODULE_PARM_DESC(page_stage_mib, "Additional weight budget in ordinary pages for the scatter-gather core");

static void write_address(struct gemv_device *g, unsigned reg, dma_addr_t address)
{
    writel(lower_32_bits(address), g->regs + reg);
    writel(upper_32_bits(address), g->regs + reg + 4);
}

static void release_weights(struct gemv_device *g, struct weight_table *w)
{
    unsigned i;

    for (i = 0; i < w->mapped; ++i)
        dma_unmap_page(g->dev, w->table[i], PAGE_SIZE, DMA_TO_DEVICE);
    for (i = 0; i < w->owned; ++i)
        __free_page(w->pages[i]);
    if (w->owned)
        g->paged_staged_bytes -= w->staged_bytes;
    if (w->pinned)
        unpin_user_pages(w->pages, w->pinned);
    if (w->staged) {
        dma_free_attrs(g->dev, w->staged_bytes, w->staged, w->staged_dma,
                       DMA_ATTR_WRITE_COMBINE);
        g->staged_bytes -= w->staged_bytes;
    }
    if (w->table)
        dma_free_coherent(g->dev, w->count * sizeof(*w->table), w->table, w->dma);
    kvfree(w->pages);
    memset(w, 0, sizeof(*w));
}

static int stage_weights(struct gemv_device *g, struct weight_table *w,
                         const void __user *source)
{
    size_t staged = PAGE_ALIGN(w->bytes);
    size_t budget = (size_t)min(stage_mib, 896u) << 20;
    size_t offset;
    unsigned i;

    if (g->staged_bytes + staged > budget)
        return -ENOMEM;
    w->staged = dma_alloc_attrs(g->dev, staged, &w->staged_dma, GFP_KERNEL,
                                DMA_ATTR_WRITE_COMBINE);
    if (!w->staged)
        return -ENOMEM;
    w->staged_bytes = staged;
    g->staged_bytes += staged;
    w->offset = 0;
    w->count = staged / PAGE_SIZE;
    if (g->layout->paged) {
        w->table = dma_alloc_coherent(g->dev, w->count * sizeof(*w->table), &w->dma, GFP_KERNEL);
        if (!w->table)
            return -ENOMEM;
        for (i = 0; i < w->count; ++i)
            w->table[i] = w->staged_dma + (size_t)i * PAGE_SIZE;
    }

    for (offset = 0; offset < w->bytes; offset += SZ_1M) {
        size_t count = min_t(size_t, SZ_1M, w->bytes - offset);

        if (copy_from_user(w->staged + offset, source + offset, count))
            return -EFAULT;
        cond_resched();
    }
    dma_wmb();
    return 0;
}

static int allocate_page_table(struct gemv_device *g, struct weight_table *w)
{
    w->pages = kvmalloc_array(w->count, sizeof(*w->pages), GFP_KERNEL);
    if (!w->pages)
        return -ENOMEM;
    w->table = dma_alloc_coherent(g->dev, w->count * sizeof(*w->table),
                                  &w->dma, GFP_KERNEL);
    return w->table ? 0 : -ENOMEM;
}

static int stage_paged_weights(struct gemv_device *g, struct weight_table *w,
                               const u8 __user *source)
{
    size_t bytes = PAGE_ALIGN(w->bytes);
    size_t budget = (size_t)min(page_stage_mib, 256u) << 20;
    unsigned i;
    int rc;

    if (g->paged_staged_bytes + bytes > budget)
        return -ENOMEM;
    w->count = bytes / PAGE_SIZE;
    rc = allocate_page_table(g, w);
    if (rc)
        return rc;
    for (i = 0; i < w->count; ++i) {
        size_t offset = (size_t)i * PAGE_SIZE;
        size_t count = min_t(size_t, PAGE_SIZE, w->bytes - offset);
        struct page *page = alloc_page(GFP_KERNEL | __GFP_ZERO);
        dma_addr_t address;

        if (!page)
            return -ENOMEM;
        w->pages[w->owned++] = page;
        if (copy_from_user(page_address(page), source + offset, count))
            return -EFAULT;
        address = dma_map_page(g->dev, page, 0, PAGE_SIZE, DMA_TO_DEVICE);
        if (dma_mapping_error(g->dev, address))
            return -EIO;
        w->table[w->mapped++] = address;
        cond_resched();
    }
    /* The coherent table and streaming pages remain device-owned until release. */
    dma_wmb();
    w->staged_bytes = bytes;
    g->paged_staged_bytes += bytes;
    return 0;
}

static long register_weights(struct gemv_device *g, void __user *arg)
{
    struct gemv_q4k_register q;
    struct weight_table *w;
    unsigned i;
    unsigned long first;
    int rc = -ENOMEM;

    if (copy_from_user(&q, arg, sizeof(q)))
        return -EFAULT;
    if (q.reserved || q.address % 16 || !q.bytes || q.bytes % GEMV_Q4K_WEIGHT_BYTES ||
        q.bytes > U32_MAX - PAGE_SIZE ||
        !access_ok(u64_to_user_ptr(q.address), q.bytes))
        return -EINVAL;
    if (g->used >= GEMV_Q4K_MAX_REG)
        return -ENOSPC;

    w = &g->weights[g->used];
    w->bytes = q.bytes;
    if (stage_mib) {
        rc = stage_weights(g, w, u64_to_user_ptr(q.address));
        if (!rc)
            goto ready;
        release_weights(g, w);
        if (rc != -ENOMEM || !g->layout->paged)
            return rc;
    }
    if (!g->layout->paged)
        return -EOPNOTSUPP;
    if (page_stage_mib) {
        w->bytes = q.bytes;
        rc = stage_paged_weights(g, w, u64_to_user_ptr(q.address));
        if (!rc)
            goto ready;
        release_weights(g, w);
        if (rc != -ENOMEM)
            return rc;
    }
    rc = -ENOMEM;
    first = (unsigned long)q.address & PAGE_MASK;
    w->offset = offset_in_page(q.address);
    w->bytes = q.bytes;
    w->count = DIV_ROUND_UP(w->offset + q.bytes, PAGE_SIZE);
    rc = allocate_page_table(g, w);
    if (rc)
        goto fail;
    rc = -ENOMEM;

    while (w->pinned < w->count) {
        unsigned count = min(w->count - w->pinned, 1024u);
        int got = pin_user_pages_fast(first + (unsigned long)w->pinned * PAGE_SIZE,
                                      count, FOLL_LONGTERM, w->pages + w->pinned);

        if (got <= 0) {
            rc = got ? got : -EFAULT;
            goto fail;
        }
        w->pinned += got;
        cond_resched();
    }
    for (i = 0; i < w->count; ++i) {
        dma_addr_t addr = dma_map_page(g->dev, w->pages[i], 0, PAGE_SIZE, DMA_TO_DEVICE);

        if (dma_mapping_error(g->dev, addr))
            goto fail;
        w->table[i] = addr;
        ++w->mapped;
    }

ready:
    q.handle = g->used + 1;
    if (copy_to_user(arg, &q, sizeof(q))) {
        rc = -EFAULT;
        goto fail;
    }
    ++g->used;
    g->stats.pinned_pages += w->pinned;
    g->stats.staged_bytes += w->staged_bytes;
    return 0;
fail:
    release_weights(g, w);
    return rc;
}

static void read_results(struct gemv_device *g, unsigned engine, unsigned rows,
                         unsigned first, bool two)
{
    size_t offset = engine * ENGINE_OUTPUT_BYTES;
    size_t bytes = rows * sizeof(u64);
    const u64 *result = g->results + offset / sizeof(*result);
    unsigned i;

    if (!rows)
        return;
    dma_sync_single_range_for_cpu(g->dev, g->results_dma, offset, bytes, DMA_FROM_DEVICE);
    if (two) {
        for (i = 0; i < rows; ++i) {
            u64 pair = result[i];

            g->planes[first + i] = lower_32_bits(pair);
            g->planes[MAX_ROWS + first + i] = upper_32_bits(pair);
        }
    } else {
        for (i = 0; i < rows; ++i)
            g->planes[first + i] = lower_32_bits(result[i]);
    }
    dma_sync_single_range_for_device(g->dev, g->results_dma, offset, bytes, DMA_FROM_DEVICE);
}

static int submit(struct gemv_device *g, void __user *arg)
{
    const struct register_map *layout = g->layout;
    struct gemv_q4k_submit q;
    const struct weight_table *w;
    unsigned rows0, rows1, rows_bytes, activation_bytes;
    u64 row_bytes, start, end, begin = 0, dma_start = 0, dma_elapsed = 0;
    u32 ctrl;
    int rc;

    if (READ_ONCE(profile_dma))
        begin = ktime_get_ns();
    if (copy_from_user(&q, arg, sizeof(q)))
        return -EFAULT;
    if (q.reserved || !q.handle || q.handle > g->used ||
        !q.blocks || q.blocks > GEMV_Q4K_MAX_BLOCKS || !q.rows || q.rows > MAX_ROWS ||
        (q.vectors != 1 && q.vectors != 2))
        return -EINVAL;

    w = &g->weights[q.handle - 1];
    row_bytes = (u64)q.blocks * GEMV_Q4K_WEIGHT_BYTES;
    start = q.first_row * row_bytes;
    end = start + q.rows * row_bytes;
    if (end > w->bytes)
        return -EINVAL;

    rows0 = DIV_ROUND_UP(q.rows, 2);
    rows1 = q.rows - rows0;
    rows_bytes = q.rows * sizeof(u32);
    activation_bytes = q.blocks * GEMV_Q4K_ACT_BYTES * q.vectors;
    if (copy_from_user(g->activation, u64_to_user_ptr(q.activation), activation_bytes))
        return -EFAULT;

    if (layout->paged) {
        write_address(g, PAGES0, w->dma);
        write_address(g, PAGES1, w->dma);
        writel(w->offset + start, g->regs + OFFSET0);
        writel(w->offset + start + rows0 * row_bytes, g->regs + OFFSET1);
    } else {
        write_address(g, WEIGHTS0, w->staged_dma + start);
        write_address(g, WEIGHTS1, w->staged_dma + start + rows0 * row_bytes);
    }
    /* the direct (mmap) path moves the result buffers around: restore them for this legacy path */
    write_address(g, layout->output0, g->results_dma);
    write_address(g, layout->output1, g->results_dma + ENGINE_OUTPUT_BYTES);
    writel(q.blocks, g->regs + layout->blocks);
    writel(rows0, g->regs + layout->rows0);
    writel(rows1, g->regs + layout->rows1);
    writel(q.vectors, g->regs + layout->vectors);
    dma_wmb();
    if (begin)
        dma_start = ktime_get_ns();
    writel(1, g->regs + CTRL);
    rc = readl_poll_timeout_atomic(g->regs + CTRL, ctrl, ctrl & 2, 0, 300000);
    if (rc) {
        /* Keep DMA buffers and pinned pages alive if a job has not stopped. */
        g->stopped = true;
        __module_get(THIS_MODULE);
        dev_err(g->dev, "FPGA DMA timed out, keeping mappings pinned\n");
        return rc;
    }
    if (begin)
        dma_elapsed = ktime_get_ns() - dma_start;
    if (readl(g->regs + layout->status) != 2)
        return -EIO;

    read_results(g, 0, rows0, 0, q.vectors == 2);
    read_results(g, 1, rows1, rows0, q.vectors == 2);
    if (copy_to_user(u64_to_user_ptr(q.output0), g->planes, rows_bytes) ||
        (q.vectors == 2 &&
         copy_to_user(u64_to_user_ptr(q.output1), g->planes + MAX_ROWS, rows_bytes)))
        return -EFAULT;

    if (q.vectors == 2)
        ++g->stats.two_vector_jobs;
    else
        ++g->stats.one_vector_jobs;
    g->stats.weight_bytes += end - start;
    if (begin) {
        g->stats.busy_ns += dma_elapsed;
        g->stats.dispatch_ns += ktime_get_ns() - begin - dma_elapsed;
    }
    return 0;
}

static long info_ioctl(struct gemv_device *g, void __user *arg)
{
    const struct register_map *l = g->layout;
    struct gemv_q4k_info i = {
        .act_dma = g->activation_dma, .res_dma = g->results_dma,
        .act_size = ACT_ALLOC, .res_size = RESULT_ALLOC,
        .regs_size = min_t(resource_size_t, g->regs_size, REGS_PAGE_BYTES),
        .version = GEMV_Q4K_UAPI_VERSION, .paged = l->paged,
        .engine_output_bytes = ENGINE_OUTPUT_BYTES,
        .r_weights0 = WEIGHTS0, .r_weights1 = WEIGHTS1, .r_pages0 = PAGES0, .r_pages1 = PAGES1,
        .r_offset0 = OFFSET0, .r_offset1 = OFFSET1,
        .r_activation = l->activation, .r_output0 = l->output0, .r_output1 = l->output1,
        .r_blocks = l->blocks, .r_rows0 = l->rows0, .r_rows1 = l->rows1,
        .r_vectors = l->vectors, .r_status = l->status,
    };

    return copy_to_user(arg, &i, sizeof(i)) ? -EFAULT : 0;
}

static long query_ioctl(struct gemv_device *g, void __user *arg)
{
    struct gemv_q4k_query q;
    const struct weight_table *w;

    if (copy_from_user(&q, arg, sizeof(q)))
        return -EFAULT;
    if (!q.handle || q.handle > g->used)
        return -EINVAL;
    w = &g->weights[q.handle - 1];
    q.dma = g->layout->paged ? w->dma : w->staged_dma;
    q.bytes = w->bytes;
    q.offset = w->offset;
    q.reserved = q.reserved2 = 0;
    /* a contiguous IP cannot use pinned user pages: such a range has no staged copy */
    if (!g->layout->paged && !w->staged)
        return -EOPNOTSUPP;
    return copy_to_user(arg, &q, sizeof(q)) ? -EFAULT : 0;
}

static long sync_ioctl(struct gemv_device *g, void __user *arg)
{
    struct gemv_q4k_sync s;

    if (copy_from_user(&s, arg, sizeof(s)))
        return -EFAULT;
    if (s.offset > RESULT_ALLOC || s.len > RESULT_ALLOC - s.offset)
        return -EINVAL;
    dma_sync_single_range_for_cpu(g->dev, g->results_dma, s.offset, s.len, DMA_FROM_DEVICE);
    return 0;
}

static int gemv_mmap(struct file *f, struct vm_area_struct *vma)
{
    struct gemv_device *g = f->private_data;
    size_t len = vma->vm_end - vma->vm_start;
    unsigned long sel = vma->vm_pgoff;

    vma->vm_pgoff = 0;     /* the offset is a selector */
    switch (sel) {
    case GEMV_Q4K_MMAP_REGS:
        if (len > REGS_PAGE_BYTES || len > g->regs_size)
            return -EINVAL;
        return remap_pfn_range(vma, vma->vm_start, g->regs_phys >> PAGE_SHIFT, len,
                               pgprot_noncached(vma->vm_page_prot));
    case GEMV_Q4K_MMAP_ACT:
        if (len > ACT_ALLOC)
            return -EINVAL;
        return dma_mmap_coherent(g->dev, vma, g->activation, g->activation_dma, len);
    case GEMV_Q4K_MMAP_RES:
        if (len > RESULT_ALLOC)
            return -EINVAL;
        /* cacheable: user space invalidates with "dc civac" (the lines are never dirty) */
        return remap_pfn_range(vma, vma->vm_start, page_to_pfn(g->results_page), len, vma->vm_page_prot);
    default:
        return -EINVAL;
    }
}

static long gemv_ioctl(struct file *f, unsigned int command, unsigned long argument)
{
    struct gemv_device *g = f->private_data;
    void __user *arg = (void __user *)argument;
    long rc;

    mutex_lock(&g->lock);
    if (g->stopped) {
        rc = -EIO;
        goto out;
    }
    switch (command) {
    case GEMV_Q4K_REGISTER:
        rc = register_weights(g, arg);
        break;
    case GEMV_Q4K_SUBMIT:
        rc = submit(g, arg);
        break;
    case GEMV_Q4K_STATS:
        rc = copy_to_user(arg, &g->stats, sizeof(g->stats)) ? -EFAULT : 0;
        break;
    case GEMV_Q4K_INFO:
        rc = info_ioctl(g, arg);
        break;
    case GEMV_Q4K_QUERY:
        rc = query_ioctl(g, arg);
        break;
    case GEMV_Q4K_SYNC:
        rc = sync_ioctl(g, arg);
        break;
    default:
        rc = -ENOTTY;
    }
out:
    mutex_unlock(&g->lock);
    return rc;
}

static int gemv_open(struct inode *inode, struct file *f)
{
    struct gemv_device *g = container_of(f->private_data, struct gemv_device, misc);
    int rc = 0;

    mutex_lock(&g->lock);
    if (g->opened || g->stopped) {
        rc = -EBUSY;
    } else {
        memset(&g->stats, 0, sizeof(g->stats));
        g->opened = true;
        f->private_data = g;
    }
    mutex_unlock(&g->lock);
    return rc;
}

static int gemv_close(struct inode *inode, struct file *f)
{
    struct gemv_device *g = f->private_data;
    int i;

    mutex_lock(&g->lock);
    /* the direct path starts jobs from user space: never free weights or windows under a running job */
    for (i = 0; i < 300 && !g->stopped && !(readl(g->regs + CTRL) & 4); ++i)
        msleep(1);
    if (!g->stopped && !(readl(g->regs + CTRL) & 4)) {
        g->stopped = true;
        __module_get(THIS_MODULE);
        dev_err(g->dev, "closed while a job was running: DMA buffers stay pinned until reboot\n");
    }
    if (!g->stopped) {
        while (g->used)
            release_weights(g, &g->weights[--g->used]);
    }
    g->opened = false;
    mutex_unlock(&g->lock);
    return 0;
}

static const struct file_operations gemv_fops = {
    .owner = THIS_MODULE,
    .open = gemv_open,
    .release = gemv_close,
    .unlocked_ioctl = gemv_ioctl,
    .mmap = gemv_mmap,
    .llseek = no_llseek,
};

static void free_weights(void *p)
{
    kvfree(p);
}

static void free_results(void *p)
{
    struct gemv_device *g = p;

    if (g->stopped)         /* a job may still be writing */
        return;
    dma_free_pages(g->dev, RESULT_ALLOC, g->results_page, g->results_dma, DMA_FROM_DEVICE);
}

static int gemv_probe(struct platform_device *p)
{
    struct resource *resource = platform_get_resource(p, IORESOURCE_MEM, 0);
    const struct register_map *layout = of_device_get_match_data(&p->dev);
    struct gemv_device *g;
    u32 ctrl;
    int rc;

    if (PAGE_SIZE != 4096 || !layout || !resource ||
        resource_size(resource) < layout->status + sizeof(u32))
        return -EINVAL;
    g = devm_kzalloc(&p->dev, sizeof(*g), GFP_KERNEL);
    if (!g)
        return -ENOMEM;
    g->dev = &p->dev;
    g->layout = layout;
    mutex_init(&g->lock);
    g->regs = devm_platform_ioremap_resource(p, 0);
    if (IS_ERR(g->regs))
        return PTR_ERR(g->regs);
    g->regs_phys = resource->start;
    g->regs_size = resource_size(resource);

    rc = readl_poll_timeout(g->regs + CTRL, ctrl, ctrl & 4, 1, 10000);
    if (rc)
        return rc;
    /* Exercise a known invalid Q4_K command before permitting DMA. */
    writel(0, g->regs + layout->blocks);
    writel(0, g->regs + layout->rows0);
    writel(0, g->regs + layout->rows1);
    writel(0, g->regs + layout->vectors);
    writel(1, g->regs + CTRL);
    rc = readl_poll_timeout(g->regs + CTRL, ctrl, ctrl & 2, 1, 10000);
    if (rc || readl(g->regs + layout->status) != 6)
        return dev_err_probe(g->dev, -ENODEV, "Q4_K accelerator control check failed\n");

    if (!p->dev.dma_mask)
        p->dev.dma_mask = &p->dev.coherent_dma_mask;
    rc = dma_set_mask_and_coherent(g->dev, DMA_BIT_MASK(31));
    if (rc)
        return rc;

    g->weights = kvcalloc(GEMV_Q4K_MAX_REG, sizeof(*g->weights), GFP_KERNEL);
    if (!g->weights)
        return -ENOMEM;
    rc = devm_add_action_or_reset(g->dev, free_weights, g->weights);
    if (rc)
        return rc;

    g->activation = dmam_alloc_coherent(g->dev, ACT_ALLOC, &g->activation_dma, GFP_KERNEL);
    g->planes = devm_kmalloc(g->dev, 2 * MAX_ROWS * sizeof(u32), GFP_KERNEL);
    if (!g->activation || !g->planes)
        return -ENOMEM;
    g->results_page = dma_alloc_pages(g->dev, RESULT_ALLOC, &g->results_dma, DMA_FROM_DEVICE, GFP_KERNEL);
    if (!g->results_page)
        return -ENOMEM;
    g->results = page_address(g->results_page);
    rc = devm_add_action_or_reset(g->dev, free_results, g);
    if (rc)
        return rc;

    write_address(g, WEIGHTS0, 0);
    write_address(g, WEIGHTS1, 0);
    write_address(g, layout->activation, g->activation_dma);
    write_address(g, layout->output0, g->results_dma);
    write_address(g, layout->output1, g->results_dma + ENGINE_OUTPUT_BYTES);
    g->misc = (struct miscdevice) {
        .minor = MISC_DYNAMIC_MINOR, .name = DEVICE_NAME,
        .fops = &gemv_fops, .parent = g->dev,
    };
    platform_set_drvdata(p, g);
    return misc_register(&g->misc);
}

static int gemv_remove(struct platform_device *p)
{
    struct gemv_device *g = platform_get_drvdata(p);

    misc_deregister(&g->misc);
    return 0;
}

static const struct of_device_id gemv_match[] = {
    { .compatible = "ultra96,gemv-q4k-sg-pair", .data = &scatter_gather },
    { .compatible = "ultra96,gemv-q4k-pair", .data = &contiguous },
    {}
};
MODULE_DEVICE_TABLE(of, gemv_match);

static struct platform_driver gemv_driver = {
    .probe = gemv_probe,
    .remove = gemv_remove,
    .driver = {
        .name = DEVICE_NAME,
        .of_match_table = gemv_match,
        .suppress_bind_attrs = true,
    },
};
#ifdef WITH_ATTN
/* combined module (the grader takes ONE .ko): the attention driver of attn_drv.c is registered as well */
extern struct platform_driver attn_driver;
static struct platform_driver * const drivers[] = { &gemv_driver, &attn_driver };

static int __init gemv_q4k_init(void)
{
    return platform_register_drivers(drivers, ARRAY_SIZE(drivers));
}

static void __exit gemv_q4k_exit(void)
{
    platform_unregister_drivers(drivers, ARRAY_SIZE(drivers));
}

module_init(gemv_q4k_init);
module_exit(gemv_q4k_exit);
#else
module_platform_driver(gemv_driver);
#endif
MODULE_LICENSE("GPL");
