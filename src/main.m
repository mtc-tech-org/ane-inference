// main.m — Dynamic ANE inference for any Llama-2 architecture model
#define ACCELERATE_NEW_LAPACK
#include "../include/model_config.h"
#include "../include/model_io.h"
#include "../include/ane_compiler.h"
#include <time.h>

// Compile forward kernels for one layer
static bool compile_layer_inference(LayerKernels *lk, LayerWeights *w, const ModelConfig *cfg) {
    int DIM = cfg->dim;
    int SEQ = cfg->seq_len;
    int HIDDEN = cfg->hidden_dim;
    int HEADS = cfg->n_heads;

    // Forward attention kernel
    lk->fwdAttn = compile_kern_mil_w(gen_sdpa_fwd_taps(cfg), (@{
        @"@model_path/weights/rms1.bin": @{@"offset":@0, @"data":build_blob(w->rms_att, 1, DIM)},
        @"@model_path/weights/wq.bin": @{@"offset":@0, @"data":build_blob(w->Wq, DIM, DIM)},
        @"@model_path/weights/wk.bin": @{@"offset":@0, @"data":build_blob(w->Wk, DIM, DIM)},
        @"@model_path/weights/wv.bin": @{@"offset":@0, @"data":build_blob(w->Wv, DIM, DIM)},
        @"@model_path/weights/wo.bin": @{@"offset":@0, @"data":build_blob(w->Wo, DIM, DIM)},
        @"@model_path/weights/mask.bin": @{@"offset":@0, @"data":get_mask_blob(SEQ, HEADS)},
    }), DIM*SEQ*2, DIM*SEQ*2);

    // Forward FFN kernel
    lk->fwdFFN = compile_kern_mil_w(gen_ffn_fwd_taps(cfg), (@{
        @"@model_path/weights/rms2.bin": @{@"offset":@0, @"data":build_blob(w->rms_ffn, 1, DIM)},
        @"@model_path/weights/w1.bin": @{@"offset":@0, @"data":build_blob(w->W1, HIDDEN, DIM)},
        @"@model_path/weights/w3.bin": @{@"offset":@0, @"data":build_blob(w->W3, HIDDEN, DIM)},
        @"@model_path/weights/w2.bin": @{@"offset":@0, @"data":build_blob(w->W2, DIM, HIDDEN)},
    }), DIM*SEQ*2, DIM*SEQ*2);

    return lk->fwdAttn && lk->fwdFFN;
}

static void free_layer_kernels(LayerKernels *lk) {
    free_kern(lk->fwdAttn);
    free_kern(lk->fwdFFN);
    lk->fwdAttn = lk->fwdFFN = NULL;
}

// Forward pass through all layers
static void forward_pass(LayerKernels *kern, LayerWeights *lw, LayerActs *acts,
                         float *x_cur, float *rms_final, float *embed, float *logits,
                         uint16_t *input_tokens, const ModelConfig *cfg) {
    int DIM = cfg->dim;
    int SEQ = cfg->seq_len;
    int VOCAB = cfg->vocab_size;

    // Embedding lookup
    embed_lookup(x_cur, embed, input_tokens, DIM, SEQ);

    // Process each layer
    for (int L = 0; L < cfg->n_layers; L++) {
        LayerActs *ac = &acts[L];

        // Attention forward
        io_write_fp16(kern[L].fwdAttn->ioIn, x_cur, DIM, SEQ);
        ane_eval(kern[L].fwdAttn);
        io_read_fp16(kern[L].fwdAttn->ioOut, ac->o_out, 0, DIM, SEQ);

        // Residual connection: x2 = x_cur + o_out
        vDSP_vadd(x_cur, 1, ac->o_out, 1, ac->x2, 1, (vDSP_Length)(SEQ*DIM));

        // FFN forward
        io_write_fp16(kern[L].fwdFFN->ioIn, ac->x2, DIM, SEQ);
        ane_eval(kern[L].fwdFFN);
        io_read_fp16(kern[L].fwdFFN->ioOut, ac->ffn_out, 0, DIM, SEQ);

        // Residual connection: x_cur = x2 + ffn_out (input to next layer)
        vDSP_vadd(ac->x2, 1, ac->ffn_out, 1, x_cur, 1, (vDSP_Length)(SEQ*DIM));
    }

    // Final RMSNorm
    float *x_final = (float*)malloc(SEQ*DIM*4);
    rmsnorm(x_final, x_cur, rms_final, DIM, SEQ);

    // Classifier: logits[vocab, seq] = embed^T[vocab, dim] @ x_final[dim, seq]
    // Using cblas with channel-first layout
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                VOCAB, SEQ, DIM, 1.0f,
                embed, DIM, x_final, SEQ, 0.0f, logits, SEQ);

    free(x_final);
}

// Main
int main(int argc, char *argv[]) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        mach_timebase_info(&g_tb);

        // Parse args
        const char *model_path = "stories110M.bin";
        int max_tokens = 100;
        float temperature = 1.0f;
        int prompt_length = 1;  // Start with BOS token

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i+1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--tokens") == 0 && i+1 < argc) max_tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i+1 < argc) temperature = atof(argv[++i]);
            else if (strcmp(argv[i], "--help") == 0) {
                printf("Usage: %s [options]\n", argv[0]);
                printf("  --model <path>   Model file (llama2.c format)\n");
                printf("  --tokens <n>     Number of tokens to generate (default: 100)\n");
                printf("  --temp <f>       Sampling temperature (default: 1.0)\n");
                printf("  --help           Show this help\n");
                return 0;
            }
        }

        printf("=== ANE Inference Engine ===\n\n");

        // Load model configuration
        ModelConfig cfg;
        if (!load_model_config(&cfg, model_path)) {
            printf("ERROR: Failed to read model config from %s\n", model_path);
            return 1;
        }

        print_model_info(&cfg);

        if (!check_memory_requirements(&cfg)) {
            printf("WARNING: Proceeding anyway, but may run out of memory...\n\n");
        }

        // Allocate per-layer structures
        LayerWeights *lw = (LayerWeights*)malloc(cfg.n_layers * sizeof(LayerWeights));
        LayerActs *acts = (LayerActs*)malloc(cfg.n_layers * sizeof(LayerActs));
        LayerKernels *kern = (LayerKernels*)malloc(cfg.n_layers * sizeof(LayerKernels));

        for (int L = 0; L < cfg.n_layers; L++) {
            lw[L] = layer_weights_alloc(&cfg);
            acts[L] = layer_acts_alloc(&cfg);
            memset(&kern[L], 0, sizeof(LayerKernels));
        }

        // Allocate global weights
        float *rms_final = (float*)malloc(cfg.dim * 4);
        float *embed = (float*)malloc(cfg.vocab_size * cfg.dim * 4);

        // Load model weights
        printf("Loading weights from %s...\n", model_path);
        if (!load_model_weights(lw, rms_final, embed, model_path, &cfg)) {
            printf("ERROR: Failed to load weights\n");
            return 1;
        }
        printf("Weights loaded successfully\n\n");

        // Initialize ANE
        ane_init();

        // Compile all layers
        printf("Compiling ANE kernels for %d layers...\n", cfg.n_layers);
        uint64_t t_compile = mach_absolute_time();

        for (int L = 0; L < cfg.n_layers; L++) {
            printf("  Compiling layer %d/%d (dim=%d, hidden=%d)...\r",
                   L+1, cfg.n_layers, cfg.dim, cfg.hidden_dim);
            fflush(stdout);

            if (!compile_layer_inference(&kern[L], &lw[L], &cfg)) {
                printf("\nERROR: Compilation failed at layer %d\n", L);
                return 1;
            }
        }

        double compile_ms = tb_ms(mach_absolute_time() - t_compile);
        printf("\nCompiled %d kernels in %.0fms (%.0fms/layer)             \n\n",
               cfg.n_layers * 2, compile_ms, compile_ms / cfg.n_layers);

        // Allocate inference buffers
        float *x_cur = (float*)malloc(cfg.seq_len * cfg.dim * 4);
        float *logits = (float*)malloc(cfg.seq_len * cfg.vocab_size * 4);
        uint16_t *tokens = (uint16_t*)calloc(cfg.seq_len + max_tokens, 2);

        // Initialize with BOS token (assuming token 1 is BOS)
        tokens[0] = 1;
        int n_tokens = prompt_length;

        printf("Generating %d tokens with temperature %.2f...\n\n", max_tokens, temperature);
        srand48(time(NULL));

        uint64_t t_start = mach_absolute_time();
        double total_ane_ms = 0, total_cpu_ms = 0;

        // Generation loop
        for (int step = 0; step < max_tokens; step++) {
            uint64_t t_step = mach_absolute_time();

            // Prepare input window (last seq_len tokens)
            int start = (n_tokens > cfg.seq_len) ? n_tokens - cfg.seq_len : 0;
            int actual_len = n_tokens - start;
            uint16_t *input_tokens = tokens + start;

            // Pad if needed (left padding)
            uint16_t *padded = NULL;
            if (actual_len < cfg.seq_len) {
                padded = (uint16_t*)calloc(cfg.seq_len, 2);
                int pad_len = cfg.seq_len - actual_len;
                memcpy(padded + pad_len, input_tokens, actual_len * 2);
                input_tokens = padded;
            }

            // Forward pass
            uint64_t t_fwd = mach_absolute_time();
            forward_pass(kern, lw, acts, x_cur, rms_final, embed, logits, input_tokens, &cfg);
            double fwd_ms = tb_ms(mach_absolute_time() - t_fwd);
            total_ane_ms += fwd_ms;

            // Sample next token from last position
            uint64_t t_sample = mach_absolute_time();
            int last_pos = (actual_len == cfg.seq_len) ? cfg.seq_len - 1 : actual_len - 1;
            int next_token = sample_token(logits + last_pos * cfg.vocab_size, cfg.vocab_size, temperature);
            double sample_ms = tb_ms(mach_absolute_time() - t_sample);
            total_cpu_ms += sample_ms;

            if (padded) free(padded);

            double step_ms = tb_ms(mach_absolute_time() - t_step);

            // Append token
            tokens[n_tokens++] = next_token;

            // Print progress
            if (step % 10 == 0 || step < 5) {
                printf("Step %3d: token=%5d (%.1fms total, %.1fms fwd, %.1fms sample)\n",
                       step, next_token, step_ms, fwd_ms, sample_ms);
            } else if (step % 50 == 49) {
                printf("...\n");
            }

            // Stop on EOS (assuming token 2 is EOS)
            if (next_token == 2) {
                printf("\nGeneration stopped (EOS token)\n");
                break;
            }
        }

        double total_ms = tb_ms(mach_absolute_time() - t_start);
        int generated = n_tokens - prompt_length;

        printf("\n=== Generation Complete ===\n");
        printf("Tokens generated: %d\n", generated);
        printf("Total time:       %.1f ms\n", total_ms);
        printf("Time/token:       %.1f ms\n", total_ms / generated);
        printf("Throughput:       %.1f tokens/sec\n", generated / (total_ms / 1000.0));
        printf("ANE time:         %.1f ms (%.1f%%)\n", total_ane_ms, 100.0 * total_ane_ms / total_ms);
        printf("CPU time:         %.1f ms (%.1f%%)\n", total_cpu_ms, 100.0 * total_cpu_ms / total_ms);

        // Cleanup
        for (int L = 0; L < cfg.n_layers; L++) {
            free_layer_kernels(&kern[L]);
            layer_weights_free(&lw[L]);
            layer_acts_free(&acts[L]);
        }
        free(lw);
        free(acts);
        free(kern);
        free(rms_final);
        free(embed);
        free(x_cur);
        free(logits);
        free(tokens);

        printf("\nDone!\n");
    }
    return 0;
}
