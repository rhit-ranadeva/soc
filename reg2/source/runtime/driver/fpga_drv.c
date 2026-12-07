// SPDX-License-Identifier: GPL-2.0
#include <linux/dma-buf.h>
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
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "gemv_q4k_uapi.h"

#define DEVICE_NAME "gemv_q4k"
#define MAX_ROWS (2 * GEMV_Q4K_ENGINE_ROWS)
#define ACT_BYTES ALIGN(2 * GEMV_Q4K_MAX_BLOCKS * GEMV_Q4K_ACT_BYTES, 16)
#define ENGINE_OUTPUT_BYTES (GEMV_Q4K_ENGINE_ROWS * sizeof(u64))
#define OUTPUT_BYTES (2 * ENGINE_OUTPUT_BYTES)

#define Q4K_LINEAR_WEIGHT_FLAG 0x80000000u
#define Q4K_LINEAR_QUERY       0x514c494eu
#define Q4K_MIXED_QUERY        0x514d4958u
#define Q4K_PACKED_OUTPUT_QUERY 0x51504f55u
#define Q4K_PACKED_ONE          3u
#define Q4K_PACKED_Q3_FLAG     0x40000000u

/* Stable registers shared by the Vitis 2022.2 Q4_K builds. */
enum {
    CTRL = 0x00, WEIGHTS0 = 0x10, WEIGHTS1 = 0x1c,
    PAGES0 = 0x28, PAGES1 = 0x34, OFFSET0 = 0x64, OFFSET1 = 0x6c,
};

struct register_map {
    unsigned activation, output0, output1, blocks, rows0, rows1, vectors, status;
    bool paged;
};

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
    struct dma_buf *dmabuf;
    struct dma_buf_attachment *attachment;
    struct sg_table *sgt;
    u64 *table;
    dma_addr_t dma, staged_dma;
    void *staged;
    size_t staged_bytes;
    u64 bytes;
    unsigned offset, count, pinned, mapped, owned;
    bool packed_q3;
};

struct gemv_job {
    struct gemv_q4k_submit request;
    unsigned rows0, rows1;
    bool packed;
    u64 bytes, begin, dma_start;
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
    u32 *planes;
    dma_addr_t activation_dma, results_dma;
    struct gemv_q4k_stats stats;
    u64 imported_bytes;
    struct gemv_job job;
    bool pending;
    bool linear_staged, mixed_weights, packed_output;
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

static unsigned int reserve_mib;
module_param(reserve_mib, uint, 0444);
MODULE_PARM_DESC(reserve_mib, "Minimum MemAvailable after a staging allocation, in MiB");

static bool staging_headroom(size_t bytes)
{
    const unsigned long reserve = (unsigned long)min(reserve_mib, 1024u) << 20;

    return !reserve || (unsigned long)si_mem_available() >= (bytes + reserve) >> PAGE_SHIFT;
}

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
    if (w->sgt)
        dma_buf_unmap_attachment(w->attachment, w->sgt, DMA_TO_DEVICE);
    if (w->attachment)
        dma_buf_detach(w->dmabuf, w->attachment);
    if (w->dmabuf)
        dma_buf_put(w->dmabuf);
    kvfree(w->pages);
    memset(w, 0, sizeof(*w));
}

static int copy_packed_q3(struct weight_table *w, const u8 __user *source)
{
    const size_t blocks = w->bytes / GEMV_Q3K_PADDED_BYTES;
    u8 *buffer = kmalloc(32 * GEMV_Q3K_WEIGHT_BYTES, GFP_KERNEL);
    size_t first, i, batch;
    int rc = 0;

    if (!buffer)
        return -ENOMEM;
    for (first = 0; first < blocks; first += batch) {
        batch = min_t(size_t, blocks - first, 32);
        if (copy_from_user(buffer, source + first * GEMV_Q3K_WEIGHT_BYTES,
                           batch * GEMV_Q3K_WEIGHT_BYTES)) {
            rc = -EFAULT;
            break;
        }
        for (i = 0; i < batch; ++i) {
            u8 *dst = w->staged + (first + i) * GEMV_Q3K_PADDED_BYTES;

            memcpy(dst, buffer + i * GEMV_Q3K_WEIGHT_BYTES, GEMV_Q3K_WEIGHT_BYTES);
            memset(dst + GEMV_Q3K_WEIGHT_BYTES, 0, GEMV_Q3K_PADDED_BYTES - GEMV_Q3K_WEIGHT_BYTES);
        }
        if ((first & 4095) == 0)
            cond_resched();
    }
    kfree(buffer);
    return rc;
}

static int stage_weights(struct gemv_device *g, struct weight_table *w,
                         const void __user *source)
{
    size_t staged = PAGE_ALIGN(w->bytes);
    size_t budget = (size_t)min(stage_mib, 896u) << 20;
    size_t offset;
    unsigned i;

    if (g->staged_bytes + staged > budget || !staging_headroom(staged))
        return -ENOMEM;
    w->staged = dma_alloc_attrs(g->dev, staged, &w->staged_dma, GFP_KERNEL,
                                DMA_ATTR_WRITE_COMBINE);
    if (!w->staged)
        return -ENOMEM;
    w->staged_bytes = staged;
    g->staged_bytes += staged;
    w->offset = 0;
    w->count = staged / PAGE_SIZE;
    if (g->layout->paged && !w->packed_q3) {
        w->table = dma_alloc_coherent(g->dev, w->count * sizeof(*w->table), &w->dma, GFP_KERNEL);
        if (!w->table)
            return -ENOMEM;
        for (i = 0; i < w->count; ++i)
            w->table[i] = w->staged_dma + (size_t)i * PAGE_SIZE;
    }

    if (w->packed_q3) {
        int rc = copy_packed_q3(w, source);

        dma_wmb();
        return rc;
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

/* Copy one aligned DMA page from a native Q3_K stream, padding each block. */
static int copy_packed_q3_page(u8 *dest, const u8 __user *source, size_t offset, size_t length)
{
    while (length) {
        size_t block = offset / GEMV_Q3K_PADDED_BYTES;
        size_t intra = offset % GEMV_Q3K_PADDED_BYTES;
        size_t count = min_t(size_t, length, GEMV_Q3K_PADDED_BYTES - intra);
        size_t payload = intra < GEMV_Q3K_WEIGHT_BYTES ?
            min_t(size_t, count, GEMV_Q3K_WEIGHT_BYTES - intra) : 0;

        if (payload && copy_from_user(dest, source + block * GEMV_Q3K_WEIGHT_BYTES + intra,
                                      payload))
            return -EFAULT;
        memset(dest + payload, 0, count - payload);
        dest += count;
        offset += count;
        length -= count;
    }
    return 0;
}

static int stage_paged_weights(struct gemv_device *g, struct weight_table *w,
                               const u8 __user *source)
{
    size_t bytes = PAGE_ALIGN(w->bytes);
    size_t budget = (size_t)min(page_stage_mib, 832u) << 20;
    unsigned i;
    int rc;
    gfp_t flags = GFP_KERNEL | __GFP_ZERO;

    if (reserve_mib)
        flags |= __GFP_NORETRY | __GFP_NOWARN;
    if (g->paged_staged_bytes + bytes > budget || !staging_headroom(bytes))
        return -ENOMEM;
    w->count = bytes / PAGE_SIZE;
    rc = allocate_page_table(g, w);
    if (rc)
        return rc;
    for (i = 0; i < w->count; ++i) {
        size_t offset = (size_t)i * PAGE_SIZE;
        size_t count = min_t(size_t, PAGE_SIZE, w->bytes - offset);
        struct page *page = alloc_page(flags);
        dma_addr_t address;

        if (!page)
            return -ENOMEM;
        w->pages[w->owned++] = page;
        if (w->packed_q3) {
            rc = copy_packed_q3_page(page_address(page), source, offset, count);
            if (rc)
                return rc;
        } else if (copy_from_user(page_address(page), source + offset, count)) {
            return -EFAULT;
        }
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
    unsigned i, block_bytes;
    unsigned long first;
    int rc = -ENOMEM;

    if (copy_from_user(&q, arg, sizeof(q)))
        return -EFAULT;
    switch (q.reserved) {
    case 0:
    case GEMV_REGISTER_Q4_K_DIRECT:
        block_bytes = GEMV_Q4K_WEIGHT_BYTES;
        break;
    case GEMV_REGISTER_Q3_K:
        block_bytes = GEMV_Q3K_WEIGHT_BYTES;
        break;
    case GEMV_REGISTER_Q3_K_PADDED_DIRECT:
        block_bytes = GEMV_Q3K_PADDED_BYTES;
        break;
    default:
        return -EINVAL;
    }
    if ((q.reserved == GEMV_REGISTER_Q3_K || q.reserved == GEMV_REGISTER_Q3_K_PADDED_DIRECT) &&
        !g->mixed_weights)
        return -EOPNOTSUPP;
    if (q.address % 16 || !q.bytes || q.bytes >= BIT(30) - PAGE_SIZE ||
        q.bytes % block_bytes || !access_ok(u64_to_user_ptr(q.address), q.bytes))
        return -EINVAL;
    if (g->used >= GEMV_Q4K_MAX_REG)
        return -ENOSPC;

    w = &g->weights[g->used];
    if (q.reserved == GEMV_REGISTER_Q3_K) {
        const size_t padded = (q.bytes / GEMV_Q3K_WEIGHT_BYTES) * GEMV_Q3K_PADDED_BYTES;

        if (padded >= BIT(30) - PAGE_SIZE)
            return -E2BIG;
        w->packed_q3 = true;
        w->bytes = padded;
        rc = stage_mib ? stage_weights(g, w, u64_to_user_ptr(q.address)) : -ENOSPC;
        if (!rc)
            goto ready;
        if ((rc != -ENOMEM && rc != -ENOSPC) || !page_stage_mib)
            goto fail;
        release_weights(g, w);
        w->packed_q3 = true;
        w->bytes = padded;
        rc = stage_paged_weights(g, w, u64_to_user_ptr(q.address));
        if (rc)
            goto fail;
        goto ready;
    }
    w->bytes = q.bytes;
    if (q.reserved == 0 && stage_mib) {
        rc = stage_weights(g, w, u64_to_user_ptr(q.address));
        if (!rc)
            goto ready;
        release_weights(g, w);
        if (rc != -ENOMEM || !g->layout->paged)
            return rc;
    }
    if (!g->layout->paged)
        return -EOPNOTSUPP;
    if (q.reserved == 0 && page_stage_mib) {
        w->bytes = q.bytes;
        rc = stage_paged_weights(g, w, u64_to_user_ptr(q.address));
        if (!rc)
            goto ready;
        release_weights(g, w);
        if (rc != -ENOMEM)
            return rc;
    }
    rc = -ENOMEM;
    w->packed_q3 = q.reserved == GEMV_REGISTER_Q3_K_PADDED_DIRECT;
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

        if (dma_mapping_error(g->dev, addr)) {
            rc = -EIO;
            goto fail;
        }
        w->table[i] = addr;
        ++w->mapped;
    }
    dma_wmb();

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

static long import_weights(struct gemv_device *g, void __user *arg)
{
    struct gemv_q4k_import q;
    struct weight_table *w;
    struct scatterlist *sg;
    size_t skip;
    unsigned i, page = 0, block_bytes;
    int rc;

    if (copy_from_user(&q, arg, sizeof(q)))
        return -EFAULT;
    if (!g->layout->paged)
        return -EOPNOTSUPP;
    if (q.format == GEMV_REGISTER_Q3_K_PADDED_DIRECT) {
        if (!g->mixed_weights)
            return -EOPNOTSUPP;
        block_bytes = GEMV_Q3K_PADDED_BYTES;
    } else if (q.format == GEMV_REGISTER_Q4_K_DIRECT) {
        block_bytes = GEMV_Q4K_WEIGHT_BYTES;
    } else {
        return -EINVAL;
    }
    if (q.reserved || !IS_ALIGNED(q.offset, 16) || !q.bytes ||
        q.bytes >= BIT(30) - PAGE_SIZE || q.bytes % block_bytes)
        return -EINVAL;
    if (g->used >= GEMV_Q4K_MAX_REG)
        return -ENOSPC;

    w = &g->weights[g->used];
    w->dmabuf = dma_buf_get(q.fd);
    if (IS_ERR(w->dmabuf)) {
        rc = PTR_ERR(w->dmabuf);
        w->dmabuf = NULL;
        return rc;
    }
    if (q.offset > w->dmabuf->size || q.bytes > w->dmabuf->size - q.offset) {
        rc = -EINVAL;
        goto fail;
    }

    w->attachment = dma_buf_attach(w->dmabuf, g->dev);
    if (IS_ERR(w->attachment)) {
        rc = PTR_ERR(w->attachment);
        w->attachment = NULL;
        goto fail;
    }
    w->sgt = dma_buf_map_attachment(w->attachment, DMA_TO_DEVICE);
    if (IS_ERR(w->sgt)) {
        rc = PTR_ERR(w->sgt);
        w->sgt = NULL;
        goto fail;
    }

    w->bytes = q.bytes;
    w->offset = offset_in_page(q.offset);
    w->count = DIV_ROUND_UP(w->offset + q.bytes, PAGE_SIZE);
    w->packed_q3 = q.format == GEMV_REGISTER_Q3_K_PADDED_DIRECT;
    w->table = dma_alloc_coherent(g->dev, w->count * sizeof(*w->table), &w->dma, GFP_KERNEL);
    if (!w->table) {
        rc = -ENOMEM;
        goto fail;
    }
    skip = q.offset - w->offset;
    for_each_sg(w->sgt->sgl, sg, w->sgt->nents, i) {
        const dma_addr_t address = sg_dma_address(sg);
        const size_t length = sg_dma_len(sg);
        size_t offset;

        if (!IS_ALIGNED(address, PAGE_SIZE) || !IS_ALIGNED(length, PAGE_SIZE)) {
            rc = -EINVAL;
            goto fail;
        }
        if (skip >= length) {
            skip -= length;
            continue;
        }
        for (offset = skip; offset < length && page < w->count; offset += PAGE_SIZE)
            w->table[page++] = address + offset;
        skip = 0;
        if (page == w->count)
            break;
    }
    if (page != w->count) {
        rc = -EINVAL;
        goto fail;
    }
    dma_wmb();
    q.handle = g->used + 1;
    if (copy_to_user(arg, &q, sizeof(q))) {
        rc = -EFAULT;
        goto fail;
    }
    ++g->used;
    g->imported_bytes += q.bytes;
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

static int copy_packed_result(struct gemv_device *g, unsigned engine, unsigned rows,
                              u32 __user *destination)
{
    size_t offset = engine * ENGINE_OUTPUT_BYTES;
    size_t bytes = rows * sizeof(u32);
    size_t dma_bytes = ALIGN(bytes, sizeof(u64));
    const u64 *result = g->results + offset / sizeof(*result);
    int rc;

    if (!rows)
        return 0;
    dma_sync_single_range_for_cpu(g->dev, g->results_dma, offset, dma_bytes, DMA_FROM_DEVICE);
    rc = copy_to_user(destination, result, bytes) ? -EFAULT : 0;
    dma_sync_single_range_for_device(g->dev, g->results_dma, offset, dma_bytes, DMA_FROM_DEVICE);
    return rc;
}

static int start_job(struct gemv_device *g, void __user *arg, bool async)
{
    const struct register_map *layout = g->layout;
    struct gemv_q4k_submit q;
    const struct weight_table *w;
    unsigned rows0, rows1, activation_bytes;
    bool packed;
    u64 row_bytes, start, end, begin = 0;

    if (!async && READ_ONCE(profile_dma))
        begin = ktime_get_ns();
    if (copy_from_user(&q, arg, sizeof(q)))
        return -EFAULT;
    if (q.reserved || !q.handle || q.handle > g->used ||
        !q.blocks || q.blocks > GEMV_Q4K_MAX_BLOCKS || !q.rows || q.rows > MAX_ROWS ||
        (q.vectors != 1 && q.vectors != 2))
        return -EINVAL;

    w = &g->weights[q.handle - 1];
    row_bytes = (u64)q.blocks * (w->packed_q3 ? GEMV_Q3K_PADDED_BYTES : GEMV_Q4K_WEIGHT_BYTES);
    start = q.first_row * row_bytes;
    end = start + q.rows * row_bytes;
    if (end > w->bytes)
        return -EINVAL;

    rows0 = DIV_ROUND_UP(q.rows, 2);
    rows1 = q.rows - rows0;
    activation_bytes = q.blocks * GEMV_Q4K_ACT_BYTES * q.vectors;
    if (copy_from_user(g->activation, u64_to_user_ptr(q.activation), activation_bytes))
        return -EFAULT;

    if (g->linear_staged && w->staged) {
        const u32 flags = Q4K_LINEAR_WEIGHT_FLAG | (w->packed_q3 ? Q4K_PACKED_Q3_FLAG : 0);

        write_address(g, WEIGHTS0, w->staged_dma + start);
        write_address(g, WEIGHTS1, w->staged_dma + start + rows0 * row_bytes);
        writel(flags, g->regs + OFFSET0);
        writel(flags, g->regs + OFFSET1);
    } else if (layout->paged) {
        const u32 flags = w->packed_q3 ? Q4K_PACKED_Q3_FLAG : 0;

        if (g->linear_staged) {
            write_address(g, WEIGHTS0, 0);
            write_address(g, WEIGHTS1, 0);
        }
        write_address(g, PAGES0, w->dma);
        write_address(g, PAGES1, w->dma);
        writel(flags | (w->offset + start), g->regs + OFFSET0);
        writel(flags | (w->offset + start + rows0 * row_bytes), g->regs + OFFSET1);
    } else {
        write_address(g, WEIGHTS0, w->staged_dma + start);
        write_address(g, WEIGHTS1, w->staged_dma + start + rows0 * row_bytes);
    }
    writel(q.blocks, g->regs + layout->blocks);
    writel(rows0, g->regs + layout->rows0);
    writel(rows1, g->regs + layout->rows1);
    packed = g->packed_output && q.vectors == 1;
    writel(packed ? Q4K_PACKED_ONE : q.vectors, g->regs + layout->vectors);
    g->job = (struct gemv_job) {
        .request = q, .rows0 = rows0, .rows1 = rows1,
        .packed = packed, .bytes = end - start, .begin = begin,
    };
    g->pending = true;
    dma_wmb();
    if (begin)
        g->job.dma_start = ktime_get_ns();
    writel(1, g->regs + CTRL);
    return 0;
}

static int finish_job(struct gemv_device *g, struct gemv_q4k_finish *timing, bool discard)
{
    const struct gemv_job *job = &g->job;
    const struct gemv_q4k_submit q = job->request;
    const unsigned rows0 = job->rows0, rows1 = job->rows1;
    const unsigned rows_bytes = q.rows * sizeof(u32);
    u64 wait_start = 0, done = 0;
    u32 ctrl;
    int rc = 0;

    if (!g->pending)
        return -EINVAL;
    if (timing)
        wait_start = ktime_get_ns();
    ctrl = readl(g->regs + CTRL);
    if (timing)
        timing->ready = !!(ctrl & 2);
    if (!(ctrl & 2))
        rc = readl_poll_timeout_atomic(g->regs + CTRL, ctrl, ctrl & 2, 0, 300000);
    if (timing || job->begin)
        done = ktime_get_ns();
    g->pending = false;
    if (rc) {
        /* Keep DMA buffers and pinned pages alive if a job has not stopped. */
        g->stopped = true;
        __module_get(THIS_MODULE);
        dev_err(g->dev, "FPGA DMA timed out, keeping mappings pinned\n");
        return rc;
    }
    if (discard)
        return 0;
    if (timing)
        timing->wait_ns = timing->ready ? 0 : done - wait_start;
    if (readl(g->regs + g->layout->status) != 2)
        return -EIO;

    if (job->packed) {
        u32 __user *output = u64_to_user_ptr(q.output0);

        if (copy_packed_result(g, 0, rows0, output) ||
            copy_packed_result(g, 1, rows1, output + rows0))
            return -EFAULT;
    } else {
        read_results(g, 0, rows0, 0, q.vectors == 2);
        read_results(g, 1, rows1, rows0, q.vectors == 2);
        if (copy_to_user(u64_to_user_ptr(q.output0), g->planes, rows_bytes) ||
            (q.vectors == 2 &&
             copy_to_user(u64_to_user_ptr(q.output1), g->planes + MAX_ROWS, rows_bytes)))
            return -EFAULT;
    }

    if (q.vectors == 2)
        ++g->stats.two_vector_jobs;
    else
        ++g->stats.one_vector_jobs;
    g->stats.weight_bytes += job->bytes;
    if (job->begin) {
        const u64 dma_elapsed = done - job->dma_start;

        g->stats.busy_ns += dma_elapsed;
        g->stats.dispatch_ns += ktime_get_ns() - job->begin - dma_elapsed;
    }
    if (timing)
        timing->copy_ns = ktime_get_ns() - done;
    return 0;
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
    if (g->pending && command != GEMV_Q4K_FINISH) {
        rc = -EBUSY;
        goto out;
    }
    switch (command) {
    case GEMV_Q4K_REGISTER:
        rc = register_weights(g, arg);
        break;
    case GEMV_Q4K_IMPORT:
        rc = import_weights(g, arg);
        break;
    case GEMV_Q4K_IMPORTED_BYTES:
        rc = copy_to_user(arg, &g->imported_bytes, sizeof(g->imported_bytes)) ? -EFAULT : 0;
        break;
    case GEMV_Q4K_SUBMIT:
        rc = start_job(g, arg, false);
        if (!rc)
            rc = finish_job(g, NULL, false);
        break;
    case GEMV_Q4K_START:
        rc = start_job(g, arg, true);
        break;
    case GEMV_Q4K_FINISH: {
        struct gemv_q4k_finish timing = {};

        rc = finish_job(g, &timing, false);
        if (!rc && copy_to_user(arg, &timing, sizeof(timing)))
            rc = -EFAULT;
        break;
    }
    case GEMV_Q4K_STATS:
        rc = copy_to_user(arg, &g->stats, sizeof(g->stats)) ? -EFAULT : 0;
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
        g->imported_bytes = 0;
        g->opened = true;
        f->private_data = g;
    }
    mutex_unlock(&g->lock);
    return rc;
}

static int gemv_close(struct inode *inode, struct file *f)
{
    struct gemv_device *g = f->private_data;

    mutex_lock(&g->lock);
    if (g->pending)
        finish_job(g, NULL, true);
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
    .llseek = no_llseek,
};

static void free_weights(void *p)
{
    kvfree(p);
}

static void unmap_results(void *p)
{
    struct gemv_device *g = p;

    dma_unmap_single(g->dev, g->results_dma, OUTPUT_BYTES, DMA_FROM_DEVICE);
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

    if (layout->paged) {
        /* The legacy image accepts the same probe and reports invalid arguments. */
        writel(Q4K_LINEAR_QUERY, g->regs + layout->vectors);
        writel(1, g->regs + CTRL);
        rc = readl_poll_timeout(g->regs + CTRL, ctrl, ctrl & 2, 1, 10000);
        if (rc)
            return dev_err_probe(g->dev, rc, "Q4_K capability query timed out\n");
        ctrl = readl(g->regs + layout->status);
        if (ctrl != 6 && ctrl != Q4K_LINEAR_QUERY)
            return dev_err_probe(g->dev, -ENODEV, "Unexpected Q4_K capability reply\n");
        g->linear_staged = ctrl == Q4K_LINEAR_QUERY;
        if (g->linear_staged) {
            writel(Q4K_MIXED_QUERY, g->regs + layout->vectors);
            writel(1, g->regs + CTRL);
            rc = readl_poll_timeout(g->regs + CTRL, ctrl, ctrl & 2, 1, 10000);
            if (rc)
                return dev_err_probe(g->dev, rc, "Q3_K capability query timed out\n");
            ctrl = readl(g->regs + layout->status);
            if (ctrl != 6 && ctrl != Q4K_MIXED_QUERY)
                return dev_err_probe(g->dev, -ENODEV, "Unexpected Q3_K capability reply\n");
            g->mixed_weights = ctrl == Q4K_MIXED_QUERY;
            if (g->mixed_weights) {
                writel(Q4K_PACKED_OUTPUT_QUERY, g->regs + layout->vectors);
                writel(1, g->regs + CTRL);
                rc = readl_poll_timeout(g->regs + CTRL, ctrl, ctrl & 2, 1, 10000);
                if (rc)
                    return dev_err_probe(g->dev, rc, "Packed-output capability timed out\n");
                ctrl = readl(g->regs + layout->status);
                if (ctrl != 6 && ctrl != Q4K_PACKED_OUTPUT_QUERY)
                    return -ENODEV;
                g->packed_output = ctrl == Q4K_PACKED_OUTPUT_QUERY;
            }
        }
    }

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

    g->activation = dmam_alloc_coherent(g->dev, ACT_BYTES, &g->activation_dma, GFP_KERNEL);
    g->results = devm_kmalloc(g->dev, OUTPUT_BYTES, GFP_KERNEL);
    g->planes = devm_kmalloc(g->dev, 2 * MAX_ROWS * sizeof(u32), GFP_KERNEL);
    if (!g->activation || !g->results || !g->planes)
        return -ENOMEM;
    g->results_dma = dma_map_single(g->dev, g->results, OUTPUT_BYTES, DMA_FROM_DEVICE);
    if (dma_mapping_error(g->dev, g->results_dma))
        return -EIO;
    rc = devm_add_action_or_reset(g->dev, unmap_results, g);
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

struct platform_driver gemv_driver = {
    .probe = gemv_probe,
    .remove = gemv_remove,
    .driver = {
        .name = DEVICE_NAME,
        .of_match_table = gemv_match,
        .suppress_bind_attrs = true,
    },
};
MODULE_LICENSE("GPL");
MODULE_IMPORT_NS(DMA_BUF);
