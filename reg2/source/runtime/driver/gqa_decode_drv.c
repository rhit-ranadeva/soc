#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/iopoll.h>
#include <linux/ktime.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/uaccess.h>

#include "gqa_decode_uapi.h"

#define KV_ROW_BYTES (GQA_DIMENSIONS * sizeof(u16))
#define Q_ROW_BYTES (GQA_DIMENSIONS * sizeof(u32))
#define Q_GROUP_BYTES (GQA_GROUP_HEADS * Q_ROW_BYTES)
#define KV_GROUP_BYTES (GQA_CONTEXT_MAX * KV_ROW_BYTES)
#define BULK_MAX_BYTES (GQA_GROUPS_MAX * (2 * KV_GROUP_BYTES + Q_GROUP_BYTES))
#define DMA_BYTES (2 * KV_GROUP_BYTES + 2 * Q_GROUP_BYTES)

/* Vitis HLS 2022.2 gqa_decode AXI-Lite register map. */
enum {
    AP_CTRL = 0x00, QUERY = 0x10, KEY = 0x1c, VALUE = 0x28, OUTPUT = 0x34,
    KV_TOKENS = 0x40, STRIDE = 0x48, SCALE = 0x50, STATUS = 0x58
};

struct gqa_device {
    struct device *dev;
    struct miscdevice misc;
    struct mutex lock;
    void __iomem *regs;
    u8 *dma_buffer;
    dma_addr_t dma_address;
    u8 *bulk_buffer;
    dma_addr_t bulk_dma;
    struct page *arena_pages;
    dma_addr_t arena_dma;
    size_t arena_bytes;
    struct ultra96_gqa_stats stats;
    bool stopped;
};

static unsigned long direct_layers;
static unsigned long interleaved_layers;
module_param(direct_layers, ulong, 0444);
module_param(interleaved_layers, ulong, 0444);

static bool bulk_input = true;
module_param(bulk_input, bool, 0644);
MODULE_PARM_DESC(bulk_input, "Stage a full interleaved FP16 KV layer in cacheable memory");

static void write_address(struct gqa_device *g, unsigned reg, dma_addr_t address)
{
    writel(lower_32_bits(address), g->regs + reg);
    writel(upper_32_bits(address), g->regs + reg + 4);
}

static bool user_range(u64 address, u64 size)
{
    return address && access_ok(u64_to_user_ptr(address), size);
}

static bool valid_request(const struct ultra96_gqa_request *r)
{
    const u32 max_stride = 1u << 20;
    u64 query_size, key_size, value_size;

    if (!r->tokens || r->tokens > GQA_CONTEXT_MAX || !r->groups ||
        r->groups > GQA_GROUPS_MAX || !r->scale_bits || r->scale_bits >= 0x7f800000u ||
        r->query_head_bytes < Q_ROW_BYTES || r->query_head_bytes > max_stride ||
        r->key_token_bytes < KV_ROW_BYTES || r->key_token_bytes > max_stride ||
        r->value_token_bytes < KV_ROW_BYTES || r->value_token_bytes > max_stride ||
        r->key_group_bytes < KV_ROW_BYTES || r->key_group_bytes > max_stride ||
        r->value_group_bytes < KV_ROW_BYTES || r->value_group_bytes > max_stride)
        return false;

    query_size = (r->groups * GQA_GROUP_HEADS - 1ull) * r->query_head_bytes + Q_ROW_BYTES;
    key_size = (r->groups - 1ull) * r->key_group_bytes +
               (r->tokens - 1ull) * r->key_token_bytes + KV_ROW_BYTES;
    value_size = (r->groups - 1ull) * r->value_group_bytes +
                 (r->tokens - 1ull) * r->value_token_bytes + KV_ROW_BYTES;
    return user_range(r->query, query_size) && user_range(r->key, key_size) &&
           user_range(r->value, value_size) && user_range(r->output, r->groups * Q_GROUP_BYTES);
}

static int copy_rows(u8 *to, u64 address, unsigned count, unsigned width, u32 stride)
{
    const u8 __user *from = u64_to_user_ptr(address);
    unsigned i;

    if (width == stride)
        return copy_from_user(to, from, count * width) ? -EFAULT : 0;
    for (i = 0; i < count; ++i)
        if (copy_from_user(to + i * width, from + i * stride, width))
            return -EFAULT;
    return 0;
}

static void unmap_bulk(void *data)
{
    struct gqa_device *g = data;

    dma_unmap_single(g->dev, g->bulk_dma, BULK_MAX_BYTES, DMA_TO_DEVICE);
}

static bool interleaved_layout(const struct ultra96_gqa_request *r)
{
    unsigned stride = r->groups * KV_ROW_BYTES;

    return r->key_token_bytes == stride && r->value_token_bytes == stride &&
           r->key_group_bytes == KV_ROW_BYTES && r->value_group_bytes == KV_ROW_BYTES;
}

static int stage_bulk(struct gqa_device *g, const struct ultra96_gqa_request *r)
{
    size_t query_bytes = r->groups * Q_GROUP_BYTES;
    size_t kv_bytes = r->tokens * r->key_token_bytes;
    size_t live_bytes = query_bytes + 2 * kv_bytes;
    int rc = 0;

    dma_sync_single_range_for_cpu(g->dev, g->bulk_dma, 0, live_bytes, DMA_TO_DEVICE);
    if (copy_rows(g->bulk_buffer, r->query, r->groups * GQA_GROUP_HEADS,
                  Q_ROW_BYTES, r->query_head_bytes) ||
        copy_from_user(g->bulk_buffer + query_bytes, u64_to_user_ptr(r->key), kv_bytes) ||
        copy_from_user(g->bulk_buffer + query_bytes + kv_bytes, u64_to_user_ptr(r->value), kv_bytes))
        rc = -EFAULT;
    dma_sync_single_range_for_device(g->dev, g->bulk_dma, 0, live_bytes, DMA_TO_DEVICE);
    return rc;
}

static void free_arena(void *data)
{
    struct gqa_device *g = data;

    dma_free_pages(g->dev, g->arena_bytes, g->arena_pages, g->arena_dma, DMA_TO_DEVICE);
    g->arena_pages = NULL;
}

static int gqa_map(struct file *file, struct vm_area_struct *vma)
{
    struct gqa_device *g = container_of(file->private_data, struct gqa_device, misc);
    size_t bytes = vma->vm_end - vma->vm_start;
    int rc;

    if (!(vma->vm_flags & VM_SHARED) || vma->vm_pgoff || !bytes || bytes > (96u << 20))
        return -EINVAL;
    /* mmap holds the process map lock. An active ioctl may be using that map. */
    if (!mutex_trylock(&g->lock))
        return -EBUSY;
    if (g->stopped || g->arena_pages) {
        rc = -EBUSY;
        goto out;
    }
    g->arena_pages = dma_alloc_pages(g->dev, bytes, &g->arena_dma, DMA_TO_DEVICE,
                                     GFP_KERNEL | __GFP_ZERO);
    if (!g->arena_pages) {
        rc = -ENOMEM;
        goto out;
    }
    g->arena_bytes = bytes;
    rc = devm_add_action_or_reset(g->dev, free_arena, g);
    if (rc)
        goto out;
    rc = dma_mmap_pages(g->dev, vma, bytes, g->arena_pages);
    if (rc) {
        devm_release_action(g->dev, free_arena, g);
        goto out;
    }
    vma->vm_private_data = g;
    vma->vm_flags |= VM_DONTCOPY | VM_DONTDUMP | VM_DONTEXPAND;
out:
    mutex_unlock(&g->lock);
    return rc;
}

static bool arena_address(struct gqa_device *g, unsigned long address, size_t bytes,
                          dma_addr_t *dma)
{
    struct vm_area_struct *vma = find_vma(current->mm, address);
    size_t offset;

    if (!vma || address < vma->vm_start || bytes > vma->vm_end - address || (address & 15) ||
        !vma->vm_file || vma->vm_file->private_data != &g->misc || vma->vm_private_data != g)
        return false;
    if (vma->vm_pgoff > g->arena_bytes >> PAGE_SHIFT)
        return false;
    offset = (vma->vm_pgoff << PAGE_SHIFT) + address - vma->vm_start;
    if (offset > g->arena_bytes || bytes > g->arena_bytes - offset)
        return false;
    *dma = g->arena_dma + offset;
    return true;
}

static bool direct_addresses(struct gqa_device *g, const struct ultra96_gqa_request *r,
                             dma_addr_t *key, dma_addr_t *value)
{
    size_t bytes = (size_t)r->tokens * r->key_token_bytes;
    bool direct;

    if (!g->arena_pages || !current->mm)
        return false;
    mmap_read_lock(current->mm);
    direct = arena_address(g, r->key, bytes, key) && arena_address(g, r->value, bytes, value);
    mmap_read_unlock(current->mm);
    return direct;
}

static int run_layer(struct gqa_device *g, const struct ultra96_gqa_request *r)
{
    const u64 start = ktime_get_ns();
    u64 fpga_ns = 0;
    dma_addr_t direct_key = 0, direct_value = 0;
    const bool interleaved = interleaved_layout(r);
    bool bulk, direct;
    unsigned group;

    if (g->stopped)
        return -EIO;
    direct = interleaved && direct_addresses(g, r, &direct_key, &direct_value);
    bulk = !direct && interleaved && READ_ONCE(bulk_input) && g->bulk_buffer;
    if (direct) {
        /* Every live slot may have changed during prefill, shift, or rewind. */
        size_t bytes = (size_t)r->tokens * r->key_token_bytes;

        dma_sync_single_range_for_device(g->dev, g->arena_dma, direct_key - g->arena_dma,
                                         bytes, DMA_TO_DEVICE);
        dma_sync_single_range_for_device(g->dev, g->arena_dma, direct_value - g->arena_dma,
                                         bytes, DMA_TO_DEVICE);
    }
    if (bulk && stage_bulk(g, r))
        return -EFAULT;
    writel(r->tokens, g->regs + KV_TOKENS);
    writel(((bulk || direct) ? r->key_token_bytes : KV_ROW_BYTES) / 16, g->regs + STRIDE);
    writel(r->scale_bits, g->regs + SCALE);
    for (group = 0; group < r->groups; ++group) {
        u64 query = r->query + (u64)group * GQA_GROUP_HEADS * r->query_head_bytes;
        u64 key = r->key + (u64)group * r->key_group_bytes;
        u64 value = r->value + (u64)group * r->value_group_bytes;
        void __user *output = u64_to_user_ptr(r->output + group * Q_GROUP_BYTES);
        u64 submit;
        u32 control;

        if (direct) {
            if (copy_rows(g->dma_buffer, query, GQA_GROUP_HEADS, Q_ROW_BYTES, r->query_head_bytes))
                return -EFAULT;
            write_address(g, QUERY, g->dma_address);
            write_address(g, KEY, direct_key + group * KV_ROW_BYTES);
            write_address(g, VALUE, direct_value + group * KV_ROW_BYTES);
        } else if (bulk) {
            dma_addr_t key_base = g->bulk_dma + r->groups * Q_GROUP_BYTES;
            size_t kv_bytes = r->tokens * r->key_token_bytes;

            write_address(g, QUERY, g->bulk_dma + group * Q_GROUP_BYTES);
            write_address(g, KEY, key_base + group * KV_ROW_BYTES);
            write_address(g, VALUE, key_base + kv_bytes + group * KV_ROW_BYTES);
        } else {
            write_address(g, QUERY, g->dma_address);
            write_address(g, KEY, g->dma_address + Q_GROUP_BYTES);
            write_address(g, VALUE, g->dma_address + Q_GROUP_BYTES + KV_GROUP_BYTES);
            if (copy_rows(g->dma_buffer, query, GQA_GROUP_HEADS, Q_ROW_BYTES, r->query_head_bytes) ||
                copy_rows(g->dma_buffer + Q_GROUP_BYTES, key, r->tokens, KV_ROW_BYTES, r->key_token_bytes) ||
                copy_rows(g->dma_buffer + Q_GROUP_BYTES + KV_GROUP_BYTES, value, r->tokens,
                          KV_ROW_BYTES, r->value_token_bytes))
                return -EFAULT;
        }
        dma_wmb();
        submit = ktime_get_ns();
        writel(1, g->regs + AP_CTRL);
        if (readl_poll_timeout_atomic(g->regs + AP_CTRL, control, control & 2, 0, 50000)) {
            g->stopped = true;
            /* Preserve live DMA mappings if hardware never completed. */
            __module_get(THIS_MODULE);
            return -ETIMEDOUT;
        }
        fpga_ns += ktime_get_ns() - submit;
        if (readl(g->regs + STATUS) != 2)
            return -EIO;
        dma_rmb();
        if (copy_to_user(output, g->dma_buffer + Q_GROUP_BYTES + 2 * KV_GROUP_BYTES, Q_GROUP_BYTES))
            return -EFAULT;
    }
    if (direct)
        ++direct_layers;
    if (interleaved)
        ++interleaved_layers;
    ++g->stats.layers;
    g->stats.fpga_ns += fpga_ns;
    g->stats.ioctl_ns += ktime_get_ns() - start;
    g->stats.kv_bytes += 2ull * r->groups * r->tokens * KV_ROW_BYTES;
    return 0;
}

static long gqa_ioctl(struct file *file, unsigned int op, unsigned long arg)
{
    struct gqa_device *g = container_of(file->private_data, struct gqa_device, misc);
    void __user *user = (void __user *)arg;
    struct ultra96_gqa_request request;
    int rc;

    if (op != ULTRA96_GQA_RUN && op != ULTRA96_GQA_STATS)
        return -ENOTTY;
    if (op == ULTRA96_GQA_RUN) {
        if (copy_from_user(&request, user, sizeof(request)))
            return -EFAULT;
        if (!valid_request(&request))
            return -EINVAL;
    }
    if (mutex_lock_interruptible(&g->lock))
        return -ERESTARTSYS;
    if (op == ULTRA96_GQA_RUN)
        rc = run_layer(g, &request);
    else
        rc = copy_to_user(user, &g->stats, sizeof(g->stats)) ? -EFAULT : 0;
    mutex_unlock(&g->lock);
    return rc;
}

static const struct file_operations gqa_fops = {
    .owner = THIS_MODULE, .unlocked_ioctl = gqa_ioctl, .mmap = gqa_map, .llseek = no_llseek,
};

static int gqa_probe(struct platform_device *pdev)
{
    struct device *dev = &pdev->dev;
    struct resource *res = platform_get_resource(pdev, IORESOURCE_MEM, 0);
    struct gqa_device *g;
    u32 control;
    int rc;

    if (!res || resource_size(res) < STATUS + sizeof(u32))
        return -EINVAL;
    g = devm_kzalloc(dev, sizeof(*g), GFP_KERNEL);
    if (!g)
        return -ENOMEM;
    g->dev = dev;
    mutex_init(&g->lock);
    g->regs = devm_ioremap_resource(dev, res);
    if (IS_ERR(g->regs))
        return PTR_ERR(g->regs);
    rc = readl_poll_timeout(g->regs + AP_CTRL, control, control & 4, 1, 10000);
    if (rc)
        return rc;
    writel(0, g->regs + KV_TOKENS);
    writel(1, g->regs + AP_CTRL);
    rc = readl_poll_timeout(g->regs + AP_CTRL, control, control & 2, 1, 10000);
    if (rc || readl(g->regs + STATUS) != 6)
        return -ENODEV;
    if (!dev->dma_mask)
        dev->dma_mask = &dev->coherent_dma_mask;
    rc = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(31));
    if (rc)
        return rc;
    g->dma_buffer = dmam_alloc_coherent(dev, DMA_BYTES, &g->dma_address, GFP_KERNEL);
    if (!g->dma_buffer)
        return -ENOMEM;
    g->bulk_buffer = devm_kmalloc(dev, BULK_MAX_BYTES, GFP_KERNEL | __GFP_NOWARN);
    if (g->bulk_buffer) {
        g->bulk_dma = dma_map_single(dev, g->bulk_buffer, BULK_MAX_BYTES, DMA_TO_DEVICE);
        if (dma_mapping_error(dev, g->bulk_dma)) {
            devm_kfree(dev, g->bulk_buffer);
            g->bulk_buffer = NULL;
        } else {
            rc = devm_add_action_or_reset(dev, unmap_bulk, g);
            if (rc)
                return rc;
        }
    }
    write_address(g, OUTPUT, g->dma_address + Q_GROUP_BYTES + 2 * KV_GROUP_BYTES);
    g->misc = (struct miscdevice) {
        .minor = MISC_DYNAMIC_MINOR, .name = "gqa_decode", .fops = &gqa_fops,
        .parent = dev, .mode = 0600,
    };
    platform_set_drvdata(pdev, g);
    return misc_register(&g->misc);
}

static int gqa_remove(struct platform_device *pdev)
{
    struct gqa_device *g = platform_get_drvdata(pdev);

    misc_deregister(&g->misc);
    return 0;
}

static const struct of_device_id gqa_match[] = {
    { .compatible = "ultra96,grouped-fp16-attention" },
    {}
};
MODULE_DEVICE_TABLE(of, gqa_match);

struct platform_driver gqa_driver = {
    .probe = gqa_probe,
    .remove = gqa_remove,
    .driver = {
        .name = "ultra96-gqa-decode", .of_match_table = gqa_match, .suppress_bind_attrs = true,
    },
};
MODULE_LICENSE("GPL");
