// SPDX-License-Identifier: GPL-2.0
/*
 * qwen_drv.c - polling driver for the combined whole-token Qwen accelerator
 *              (HLS top qwen_accel).  Creates /dev/fpga_qwen.
 *
 * Replaces both gemv_drv.ko and attn_drv.ko: one IP, one register window, one
 * module.  It binds to the existing device-tree node of the GEMV IP
 * (compatible "ece382m,dotprod", base 0xA0000000), so the existing .dtbo is
 * reused unchanged.  No interrupts are used.
 *
 * Memory handed to user space (see qwen_abi.h):
 *   arena  dma_alloc_coherent, physically contiguous, non-cached
 *   io     cached pages (dma_alloc_pages) + explicit invalidate ioctl
 *   mbox   OCM (default, 0xFFFC0000) or a coherent DDR buffer
 *
 * Module parameters:
 *   arena_mb   requested arena size in MiB (shrinks until CMA can serve it)
 *   io_kb      logits buffer size in KiB (default 4096 = 4 columns of 151936)
 *   use_ocm    1 = mailbox in OCM, 0 = DDR (default; OCM on Ultra96 images is used by firmware)
 *   ocm_base   physical address of the mailbox in OCM (default 0xFFFE0000, inside a 48 KiB 0xdeadbeef-filled area (0xFFFDD000..0xFFFE8FFF)); only used when
 *              the device-tree node has no second "reg" entry.  If it has one
 *              (reg = <regs>, <ocm base size>), that window is claimed with
 *              request_mem_region and used instead
 *   timeout_ms default timeout of QWEN_IOC_WAIT
 */
#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/init.h>
#include <linux/version.h>
#include <linux/errno.h>
#include <linux/fs.h>
#include <linux/mm.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/dma-mapping.h>
#include <linux/miscdevice.h>
#include <linux/mutex.h>
#include <linux/proc_fs.h>
#include <linux/seq_file.h>
#include <linux/uaccess.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/sizes.h>
#include <linux/pfn.h>
#include <linux/sched.h>

#include "qwen_abi.h"
#include "qwen_regs.h"
#include "qwen_layout.h"

#define DRV_NAME "fpga_qwen"

MODULE_AUTHOR("SoC project");
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Whole-token Qwen Q8_0 accelerator driver (polling)");

static unsigned int arena_mb = 700;
module_param(arena_mb, uint, 0444);
MODULE_PARM_DESC(arena_mb, "weight+KV arena in MiB (reduced automatically if CMA is smaller)");

static unsigned int io_kb = 4096;
module_param(io_kb, uint, 0444);
MODULE_PARM_DESC(io_kb, "logits buffer in KiB");

static unsigned int use_ocm = 0;
module_param(use_ocm, uint, 0444);
MODULE_PARM_DESC(use_ocm, "1 = mailbox in OCM (only after checking that nothing else uses it), 0 = DDR (default)");

static unsigned long ocm_base = 0xFFFE0000UL;
module_param(ocm_base, ulong, 0444);
MODULE_PARM_DESC(ocm_base, "physical base of the OCM mailbox region");

static unsigned int timeout_ms = 60000;
module_param(timeout_ms, uint, 0644);
MODULE_PARM_DESC(timeout_ms, "default QWEN_IOC_WAIT timeout in ms");

static unsigned long ocm_phys;       /* mailbox base actually used */

static struct qwen_dev {
	struct device *dev;
	void __iomem  *base;

	void       *arena_cpu;
	dma_addr_t  arena_dma;
	size_t      arena_size;

	struct page *io_page;       /* cached case */
	void        *io_cpu;        /* coherent fallback */
	dma_addr_t   io_dma;
	size_t       io_size;
	bool         io_cached;

	void __iomem *ocm;          /* OCM case */
	void         *mbox_cpu;     /* DDR case */
	dma_addr_t    mbox_dma;
	size_t        mbox_size;
	bool          mbox_ocm;

	struct mutex lock;
	u64          jobs;
	bool         dead;
	bool         started;
} g;

static atomic_t opened = ATOMIC_INIT(0);

/* ---------------------------------------------------------------- regs */
static inline void qwen_wr64(u32 off, u64 v)
{
	writel(lower_32_bits(v), g.base + off);
	writel(upper_32_bits(v), g.base + off + 4);
}

static inline u64 qwen_rd64(u32 off)
{
	u64 lo = readl(g.base + off);
	u64 hi = readl(g.base + off + 4);

	return lo | (hi << 32);
}

static void qwen_irq_disable(void *base)
{
	writel(0, base + QWEN_R_GIE);
	writel(0, base + QWEN_R_IER);
	readl(base + QWEN_R_GIE);
}

static void qwen_program_pointers(void)
{
	qwen_wr64(QWEN_R_MEM0, g.arena_dma);
	qwen_wr64(QWEN_R_MEM1, g.arena_dma);
	qwen_wr64(QWEN_R_MEM2, g.arena_dma);
	qwen_wr64(QWEN_R_MEM3, g.arena_dma);
	qwen_wr64(QWEN_R_IO, g.io_dma);
	qwen_wr64(QWEN_R_CTL, g.mbox_dma);
}

/* ---------------------------------------------------------------- ioctl */
static long qwen_do_start(void)
{
	ktime_t deadline;
	u32 ctrl;
	long ret = 0;

	mutex_lock(&g.lock);
	if (g.dead) {
		ret = -EIO;
		goto out;
	}
	/* idle comes back a few cycles after the status word was written */
	deadline = ktime_add_ms(ktime_get(), 10);
	for (;;) {
		ctrl = readl(g.base + QWEN_R_AP_CTRL);
		if (ctrl & QWEN_CTRL_IDLE)
			break;
		if (ktime_compare(ktime_get(), deadline) >= 0) {
			ret = -EBUSY;
			goto out;
		}
		cpu_relax();
	}
	qwen_program_pointers();
	wmb();
	writel(QWEN_CTRL_START, g.base + QWEN_R_AP_CTRL);
	g.started = true;
	g.jobs++;
out:
	mutex_unlock(&g.lock);
	return ret;
}

static long qwen_do_wait(u32 tmo)
{
	ktime_t deadline;
	unsigned int spins = 0;
	long ret = 0;
	u32 ctrl;

	if (!tmo)
		tmo = timeout_ms;
	mutex_lock(&g.lock);
	if (g.dead) {
		ret = -EIO;
		goto out;
	}
	if (!g.started)
		goto out;
	deadline = ktime_add_ms(ktime_get(), tmo);
	for (;;) {
		ctrl = readl(g.base + QWEN_R_AP_CTRL);   /* DONE is clear on read, sticky until read */
		if (ctrl & QWEN_CTRL_DONE)
			break;
		if (ktime_compare(ktime_get(), deadline) >= 0) {
			g.dead = true;
			dev_err(g.dev, "timeout: reboot or reprogram the FPGA before reloading the driver\n");
			ret = -ETIMEDOUT;
			goto out;
		}
		cpu_relax();
		if (!(++spins & 1023))
			cond_resched();
	}
	g.started = false;
	rmb();
out:
	mutex_unlock(&g.lock);
	return ret;
}

static long qwen_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	void __user *uarg = (void __user *)arg;

	switch (cmd) {
	case QWEN_IOC_INFO: {
		struct qwen_info info = {
			.arena_size  = g.arena_size,
			.io_size     = g.io_size,
			.mbox_size   = g.mbox_size,
			.version     = QWEN_DRV_VERSION,
			.io_cached   = g.io_cached,
			.mbox_in_ocm = g.mbox_ocm,
			.arena_dma   = g.arena_dma,
			.io_dma      = g.io_dma,
			.mbox_dma    = g.mbox_dma,
			.jobs        = g.jobs,
		};
		return copy_to_user(uarg, &info, sizeof(info)) ? -EFAULT : 0;
	}
	case QWEN_IOC_START:
		return qwen_do_start();
	case QWEN_IOC_WAIT: {
		u32 tmo;

		if (get_user(tmo, (u32 __user *)uarg))
			return -EFAULT;
		return qwen_do_wait(tmo);
	}
	case QWEN_IOC_SYNC_IO: {
		struct qwen_sync s;

		if (copy_from_user(&s, uarg, sizeof(s)))
			return -EFAULT;
		if (s.offset > g.io_size || s.len > g.io_size - s.offset)
			return -EINVAL;
		if (g.io_cached)
			dma_sync_single_for_cpu(g.dev, g.io_dma + s.offset, s.len, DMA_FROM_DEVICE);
		return 0;
	}
	case QWEN_IOC_REGS: {
		struct qwen_regs r;

		mutex_lock(&g.lock);
		r.ap_ctrl = readl(g.base + QWEN_R_AP_CTRL);   /* clears DONE */
		r.gie = readl(g.base + QWEN_R_GIE);
		r.ier = readl(g.base + QWEN_R_IER);
		r.isr = readl(g.base + QWEN_R_ISR);
		r.mem0 = qwen_rd64(QWEN_R_MEM0);
		r.mem1 = qwen_rd64(QWEN_R_MEM1);
		r.mem2 = qwen_rd64(QWEN_R_MEM2);
		r.mem3 = qwen_rd64(QWEN_R_MEM3);
		r.io = qwen_rd64(QWEN_R_IO);
		r.ctl = qwen_rd64(QWEN_R_CTL);
		mutex_unlock(&g.lock);
		return copy_to_user(uarg, &r, sizeof(r)) ? -EFAULT : 0;
	}
	default:
		return -ENOTTY;
	}
}

/* ----------------------------------------------------------------- mmap */
static int qwen_mmap(struct file *file, struct vm_area_struct *vma)
{
	size_t len = vma->vm_end - vma->vm_start;
	unsigned long sel = vma->vm_pgoff;

	vma->vm_pgoff = 0;     /* the offset is a selector */
	switch (sel) {
	case QWEN_MMAP_ARENA:
		if (len > PAGE_ALIGN(g.arena_size))
			return -EINVAL;
		return dma_mmap_coherent(g.dev, vma, g.arena_cpu, g.arena_dma, len);
	case QWEN_MMAP_IO:
		if (len > PAGE_ALIGN(g.io_size))
			return -EINVAL;
		if (g.io_cached)
			return remap_pfn_range(vma, vma->vm_start, page_to_pfn(g.io_page), len,
					       vma->vm_page_prot);
		return dma_mmap_coherent(g.dev, vma, g.io_cpu, g.io_dma, len);
	case QWEN_MMAP_MBOX:
		if (len > PAGE_ALIGN(g.mbox_size))
			return -EINVAL;
		if (g.mbox_ocm)
			return remap_pfn_range(vma, vma->vm_start, ocm_phys >> PAGE_SHIFT, len,
					       pgprot_writecombine(vma->vm_page_prot));
		return dma_mmap_coherent(g.dev, vma, g.mbox_cpu, g.mbox_dma, len);
	default:
		return -EINVAL;
	}
}

static int qwen_open(struct inode *inode, struct file *file)
{
	if (atomic_cmpxchg(&opened, 0, 1))
		return -EBUSY;
	return 0;
}

static int qwen_release(struct inode *inode, struct file *file)
{
	atomic_set(&opened, 0);
	return 0;
}

static const struct file_operations qwen_fops = {
	.owner          = THIS_MODULE,
	.open           = qwen_open,
	.release        = qwen_release,
	.llseek         = no_llseek,
	.unlocked_ioctl = qwen_ioctl,
	.mmap           = qwen_mmap,
};

static struct miscdevice qwen_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = DRV_NAME,
	.fops  = &qwen_fops,
	.mode  = 0666,
};

/* ---------------------------------------------------------------- /proc */
static int qwen_proc_show(struct seq_file *f, void *v)
{
	seq_printf(f, "arena       %zu MiB @ dma 0x%llx\n", g.arena_size >> 20, (unsigned long long)g.arena_dma);
	seq_printf(f, "io          %zu KiB @ dma 0x%llx (%s)\n", g.io_size >> 10, (unsigned long long)g.io_dma,
		   g.io_cached ? "cached" : "coherent");
	seq_printf(f, "mailbox     %zu B @ 0x%llx (%s)\n", g.mbox_size, (unsigned long long)g.mbox_dma,
		   g.mbox_ocm ? "OCM" : "DDR");
	seq_printf(f, "jobs        %llu\n", (unsigned long long)g.jobs);
	seq_printf(f, "disabled    %s\n", g.dead ? "yes (timeout)" : "no");
	return 0;
}

static int qwen_proc_open(struct inode *inode, struct file *file)
{
	return single_open(file, qwen_proc_show, NULL);
}

static const struct proc_ops qwen_proc_ops = {
	.proc_open    = qwen_proc_open,
	.proc_read    = seq_read,
	.proc_lseek   = seq_lseek,
	.proc_release = single_release,
};

/* -------------------------------------------------------------- buffers */
static unsigned long qwen_pfn_of(void *cpu, size_t off)
{
	void *p = (char *)cpu + off;

	return is_vmalloc_addr(p) ? vmalloc_to_pfn(p) : PHYS_PFN(virt_to_phys(p));
}

/* The IP walks each buffer linearly from one base, so it must be contiguous. */
static bool qwen_verify_contig(struct device *dev, const char *name, void *cpu, dma_addr_t dma, size_t size)
{
	const size_t pages = size >> PAGE_SHIFT;
	const unsigned long pfn0 = qwen_pfn_of(cpu, 0);
	size_t i;

	if (((u64)pfn0 << PAGE_SHIFT) != (u64)dma)
		dev_warn(dev, "%s: bus address 0x%llx != physical 0x%llx\n", name,
			 (unsigned long long)dma, (unsigned long long)pfn0 << PAGE_SHIFT);
	for (i = 1; i < pages; i++) {
		if (qwen_pfn_of(cpu, i << PAGE_SHIFT) != pfn0 + i) {
			dev_err(dev, "%s NOT contiguous at page %zu\n", name, i);
			return false;
		}
		if (!(i & 0x3fff))
			cond_resched();
	}
	dev_info(dev, "%s: %zu pages contiguous from 0x%llx\n", name, pages, (unsigned long long)pfn0 << PAGE_SHIFT);
	return true;
}

static void qwen_free_buffers(struct device *dev)
{
	if (g.dead) {
		dev_warn(dev, "keeping DMA buffers after a timeout (late DMA); reboot to reclaim\n");
		return;
	}
	if (g.arena_cpu)
		dma_free_coherent(dev, g.arena_size, g.arena_cpu, g.arena_dma);
	if (g.io_page)
		dma_free_pages(dev, g.io_size, g.io_page, g.io_dma, DMA_FROM_DEVICE);
	if (g.io_cpu)
		dma_free_coherent(dev, g.io_size, g.io_cpu, g.io_dma);
	if (g.mbox_cpu)
		dma_free_coherent(dev, g.mbox_size, g.mbox_cpu, g.mbox_dma);
	g.arena_cpu = g.io_cpu = g.mbox_cpu = NULL;
	g.io_page = NULL;
	g.ocm = NULL;
}

/* OCM must at least be readable and writable by the CPU (words 0 and 1 are restored) */
static bool qwen_ocm_selftest(void)
{
	void __iomem *p = g.ocm;
	u32 save0, save1;
	bool ok;

	if (!p)
		p = ioremap(ocm_phys, SZ_4K);      /* module-parameter path: not claimed */
	if (!p)
		return false;
	save0 = readl(p);
	save1 = readl(p + 4);
	writel(0xA5A5F00Du, p);
	writel(0x5A5A0FF1u, p + 4);
	wmb();
	ok = readl(p) == 0xA5A5F00Du && readl(p + 4) == 0x5A5A0FF1u;
	writel(save0, p);
	writel(save1, p + 4);
	if (p != g.ocm)
		iounmap(p);
	return ok;
}

static int qwen_alloc_buffers(struct device *dev)
{
	size_t sz = (size_t)arena_mb << 20;
	int rv;

	if (!dev->dma_mask)
		dev->dma_mask = &dev->coherent_dma_mask;
	rv = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32));
	if (rv) {
		dev_err(dev, "no usable DMA mask (%d)\n", rv);
		return rv;
	}

	/* ---- logits buffer */
	g.io_size = (size_t)io_kb << 10;
	if (g.io_size < SZ_1M)
		g.io_size = SZ_1M;
	g.io_size = PAGE_ALIGN(g.io_size);
	g.io_page = dma_alloc_pages(dev, g.io_size, &g.io_dma, DMA_FROM_DEVICE, GFP_KERNEL);
	if (g.io_page) {
		g.io_cached = true;
	} else {
		dev_warn(dev, "cached logits buffer unavailable, using coherent memory\n");
		g.io_cpu = dma_alloc_coherent(dev, g.io_size, &g.io_dma, GFP_KERNEL);
		if (!g.io_cpu) {
			dev_err(dev, "cannot allocate logits buffer\n");
			return -ENOMEM;
		}
	}

	/* ---- mailbox */
	g.mbox_size = PAGE_ALIGN(QW_MBOX_BYTES);
	if (use_ocm && qwen_ocm_selftest()) {
		g.mbox_ocm = true;
		g.mbox_dma = ocm_phys;
	} else {
		if (use_ocm)
			dev_warn(dev, "OCM self test failed, mailbox falls back to DDR\n");
		g.mbox_cpu = dma_alloc_coherent(dev, g.mbox_size, &g.mbox_dma, GFP_KERNEL);
		if (!g.mbox_cpu) {
			qwen_free_buffers(dev);
			return -ENOMEM;
		}
	}

	/* ---- arena: shrink until CMA can serve it */
	if (sz < SZ_16M)
		sz = SZ_16M;
	while (sz >= SZ_16M) {
		g.arena_cpu = dma_alloc_coherent(dev, sz, &g.arena_dma, GFP_KERNEL | __GFP_NOWARN);
		if (g.arena_cpu)
			break;
		dev_warn(dev, "arena of %zu MiB does not fit, retrying smaller\n", sz >> 20);
		sz = (sz / 8) * 7;
		sz &= ~((size_t)SZ_1M - 1);
	}
	if (!g.arena_cpu) {
		dev_err(dev, "cannot allocate an arena\n");
		qwen_free_buffers(dev);
		return -ENOMEM;
	}
	g.arena_size = sz;
	if (!qwen_verify_contig(dev, "arena", g.arena_cpu, g.arena_dma, sz) ||
	    (g.io_page ? false : !qwen_verify_contig(dev, "io", g.io_cpu, g.io_dma, g.io_size)) ||
	    (g.mbox_cpu && !qwen_verify_contig(dev, "mailbox", g.mbox_cpu, g.mbox_dma, g.mbox_size))) {
		qwen_free_buffers(dev);
		return -EIO;
	}
	dev_info(dev, "arena %zu MiB @0x%llx, io %zu KiB @0x%llx (%s), mailbox %s @0x%llx\n",
		 sz >> 20, (unsigned long long)g.arena_dma, g.io_size >> 10, (unsigned long long)g.io_dma,
		 g.io_cached ? "cached" : "coherent", g.mbox_ocm ? "OCM" : "DDR",
		 (unsigned long long)g.mbox_dma);
	return 0;
}

/* ---------------------------------------------------------------- probe */
static int qwen_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct resource *r_mem;
	void __iomem *base;
	int rv;

	if (g.base)
		return -EBUSY;
	g.dev = dev;
	mutex_init(&g.lock);

	base = devm_platform_get_and_ioremap_resource(pdev, 0, &r_mem);
	if (IS_ERR(base)) {
		dev_err(dev, "cannot map accelerator registers\n");
		return PTR_ERR(base);
	}
	if (resource_size(r_mem) < QWEN_MIN_REG_BYTES) {
		dev_err(dev, "register resource too small (0x%llx)\n", (unsigned long long)resource_size(r_mem));
		return -EINVAL;
	}
	g.base = base;

	ocm_phys = ocm_base;
	g.ocm = NULL;
	if (use_ocm) {
		struct resource *r_ocm = platform_get_resource(pdev, IORESOURCE_MEM, 1);

		if (r_ocm) {
			if (resource_size(r_ocm) < QW_MBOX_BYTES) {
				dev_err(dev, "OCM resource too small (0x%llx, need 0x%x)\n",
					(unsigned long long)resource_size(r_ocm), QW_MBOX_BYTES);
				rv = -EINVAL;
				goto fail;
			}
			g.ocm = devm_ioremap_resource(dev, r_ocm);   /* claims the range */
			if (IS_ERR(g.ocm)) {
				rv = PTR_ERR(g.ocm);
				dev_err(dev, "cannot claim the OCM window %pR (already in use?): %d\n", r_ocm, rv);
				g.ocm = NULL;
				goto fail;
			}
			ocm_phys = r_ocm->start;
			dev_info(dev, "OCM window %pR claimed from the device tree\n", r_ocm);
		} else {
			dev_warn(dev, "no OCM window in the device tree, using ocm_base=0x%lx (not claimed)\n", ocm_base);
		}
	}
	dev_info(dev, "registers 0x%llx size 0x%llx, offsets from %s\n", (unsigned long long)r_mem->start,
		 (unsigned long long)resource_size(r_mem), QWEN_REGS_SRC);

	/* The PL must already be programmed: this read hangs the bus otherwise. */
	if (!(readl(g.base + QWEN_R_AP_CTRL) & QWEN_CTRL_IDLE)) {
		dev_err(dev, "accelerator is not idle (wrong bitstream or register map?)\n");
		rv = -ENODEV;
		goto fail;
	}
	qwen_irq_disable(g.base);

	rv = qwen_alloc_buffers(dev);
	if (rv)
		goto fail;
	qwen_program_pointers();

	rv = devm_add_action_or_reset(dev, qwen_irq_disable, g.base);
	if (rv)
		goto fail_buf;
	if (!proc_create(DRV_NAME, 0444, NULL, &qwen_proc_ops)) {
		rv = -ENOMEM;
		goto fail_buf;
	}
	rv = misc_register(&qwen_misc);
	if (rv) {
		remove_proc_entry(DRV_NAME, NULL);
		goto fail_buf;
	}
	dev_info(dev, "polling, /dev/%s ready\n", DRV_NAME);
	return 0;

fail_buf:
	qwen_free_buffers(dev);
fail:
	g.base = NULL;
	return rv;
}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
static void qwen_remove(struct platform_device *pdev)
#else
static int qwen_remove(struct platform_device *pdev)
#endif
{
	qwen_irq_disable(g.base);
	misc_deregister(&qwen_misc);
	remove_proc_entry(DRV_NAME, NULL);
	qwen_free_buffers(&pdev->dev);
	g.base = NULL;
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 11, 0)
	return 0;
#endif
}

static const struct of_device_id qwen_of_match[] = {
	{ .compatible = "ece382m,dotprod" },    /* node kept from the dry run */
	{ .compatible = "ece382m,gemv" },
	{ .compatible = "ece382m,qwen" },
	{ /* end */ },
};
MODULE_DEVICE_TABLE(of, qwen_of_match);

static struct platform_driver qwen_driver = {
	.driver = {
		.name = DRV_NAME,
		.of_match_table = qwen_of_match,
		.suppress_bind_attrs = true,
	},
	.probe  = qwen_probe,
	.remove = qwen_remove,
};
module_platform_driver(qwen_driver);
