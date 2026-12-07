#include <linux/module.h>
#include <linux/platform_device.h>

extern struct platform_driver gemv_driver;
extern struct platform_driver gqa_driver;

static struct platform_driver * const ultra96_drivers[] = {
    &gemv_driver,
    &gqa_driver,
};

static int __init ultra96_init(void)
{
    return platform_register_drivers(ultra96_drivers, ARRAY_SIZE(ultra96_drivers));
}

static void __exit ultra96_exit(void)
{
    platform_unregister_drivers(ultra96_drivers, ARRAY_SIZE(ultra96_drivers));
}

module_init(ultra96_init);
module_exit(ultra96_exit);
MODULE_LICENSE("GPL");
