// test_mil_generation.m - Test MIL generation for debugging
#include "../include/model_config.h"
#include "../include/ane_compiler.h"

int main() {
    @autoreleasepool {
        // Create test config for stories15M
        ModelConfig cfg;
        cfg.dim = 288;
        cfg.hidden_dim = 768;
        cfg.n_layers = 6;
        cfg.n_heads = 6;
        cfg.head_dim = 48;
        cfg.vocab_size = 32000;
        cfg.seq_len = 256;

        printf("=== Testing MIL Generation ===\n\n");

        printf("--- Attention Kernel MIL ---\n");
        NSString *attn_mil = gen_sdpa_fwd_taps(&cfg);
        printf("%s\n\n", [attn_mil UTF8String]);

        printf("--- FFN Kernel MIL ---\n");
        NSString *ffn_mil = gen_ffn_fwd_taps(&cfg);
        printf("%s\n\n", [ffn_mil UTF8String]);

        // Write to files for inspection
        [attn_mil writeToFile:@"/tmp/attn_kernel.mil" atomically:YES
                     encoding:NSUTF8StringEncoding error:nil];
        [ffn_mil writeToFile:@"/tmp/ffn_kernel.mil" atomically:YES
                    encoding:NSUTF8StringEncoding error:nil];

        printf("MIL programs written to:\n");
        printf("  /tmp/attn_kernel.mil\n");
        printf("  /tmp/ffn_kernel.mil\n");
    }
    return 0;
}
