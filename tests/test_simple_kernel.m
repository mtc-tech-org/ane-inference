// test_simple_kernel.m - Test minimal ANE kernel compilation
#include "../include/model_config.h"
#include "../include/ane_compiler.h"

// Helper functions
static void write_iosurface_fp32(IOSurfaceRef surf, const float *data, int dim, int seq) {
    IOSurfaceLock(surf, 0, NULL);
    float *buf = (float*)IOSurfaceGetBaseAddress(surf);
    memcpy(buf, data, dim * seq * sizeof(float));
    IOSurfaceUnlock(surf, 0, NULL);
}

static void read_iosurface_fp32(IOSurfaceRef surf, float *data, int dim, int seq) {
    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
    float *buf = (float*)IOSurfaceGetBaseAddress(surf);
    memcpy(data, buf, dim * seq * sizeof(float));
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
}

int main() {
    @autoreleasepool {
        mach_timebase_info(&g_tb);
        ane_init();

        printf("=== Testing Minimal ANE Kernel ===\n\n");

        // Simplest possible kernel: identity passthrough with FP16 cast
        NSString *simple_mil = @"program(1.3) {\n"
                               @"  func main<ios18>(tensor<fp32,[1,10,1,10]> x) {\n"
                               @"    string fp16 = const()[val=string(\"fp16\")];\n"
                               @"    tensor<fp16,[1,10,1,10]> x16 = cast(dtype=fp16,x=x);\n"
                               @"    string fp32 = const()[val=string(\"fp32\")];\n"
                               @"    tensor<fp32,[1,10,1,10]> out = cast(dtype=fp32,x=x16);\n"
                               @"  } -> (out);\n"
                               @"}\n";

        printf("Testing simple identity kernel...\n");
        Kern *k = compile_kern_mil_w(simple_mil, @{}, 10*10*4, 10*10*4);

        if (k) {
            printf("✓ Simple kernel compiled successfully!\n\n");

            // Test evaluation
            float test_data[100];
            for (int i = 0; i < 100; i++) test_data[i] = (float)i * 0.1f;

            write_iosurface_fp32(k->ioIn, test_data, 10, 10);
            bool ok = ane_eval(k);

            if (ok) {
                float output[100];
                read_iosurface_fp32(k->ioOut, output, 10, 10);
                printf("✓ Kernel evaluation succeeded!\n");
                printf("  Input[0] = %.2f, Output[0] = %.2f\n", test_data[0], output[0]);
                printf("  Input[99] = %.2f, Output[99] = %.2f\n", test_data[99], output[99]);
            } else {
                printf("✗ Kernel evaluation failed\n");
            }

            free_kern(k);
        } else {
            printf("✗ Simple kernel compilation failed\n");
            printf("ANE may not be available on this system\n");
            return 1;
        }
    }
    return 0;
}
