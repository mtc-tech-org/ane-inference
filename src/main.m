// main.m — Dynamic ANE inference for any Llama-2 architecture model
#define ACCELERATE_NEW_LAPACK
#include "../include/model_config.h"
#include "../include/model_io.h"
#include "../include/ane_compiler.h"
#include <time.h>

// Compile forward kernels for one layer
__attribute__((unused))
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

__attribute__((unused))
static void free_layer_kernels(LayerKernels *lk) {
    free_kern(lk->fwdAttn);
    free_kern(lk->fwdFFN);
    lk->fwdAttn = lk->fwdFFN = NULL;
}

// Forward pass for single token with KV cache
static void forward_pass_cached(LayerKernels *kern, LayerWeights *lw, LayerActs *acts,
                                float *logits, int token, int pos,
                                float *rms_final, float *embed, const ModelConfig *cfg) {
    int DIM = cfg->dim;
    int VOCAB = cfg->vocab_size;

    // Get embedding for current token
    float *x = (float*)malloc(DIM * sizeof(float));
    for (int d = 0; d < DIM; d++) {
        x[d] = embed[token * DIM + d];
    }

    // Process each layer
    for (int L = 0; L < cfg->n_layers; L++) {
        LayerActs *ac = &acts[L];
        KVCache *cache = &ac->kv_cache;

        // RMSNorm before attention
        float *x_norm = (float*)malloc(DIM * sizeof(float));
        float sum_sq = 0.0f;
        for (int d = 0; d < DIM; d++) {
            sum_sq += x[d] * x[d];
        }
        float rms = sqrtf(sum_sq / DIM + 1e-5f);
        float scale = 1.0f / rms;
        for (int d = 0; d < DIM; d++) {
            x_norm[d] = x[d] * scale * lw[L].rms_att[d];
        }

        // Attention with KV cache
        float *att_out = (float*)malloc(DIM * sizeof(float));
        attention_with_cache(att_out, x_norm, &lw[L], cache, pos, cfg);
        free(x_norm);

        // Residual connection
        for (int d = 0; d < DIM; d++) {
            x[d] += att_out[d];
        }
        free(att_out);

        // RMSNorm before FFN
        float *x2_norm = (float*)malloc(DIM * sizeof(float));
        sum_sq = 0.0f;
        for (int d = 0; d < DIM; d++) {
            sum_sq += x[d] * x[d];
        }
        rms = sqrtf(sum_sq / DIM + 1e-5f);
        scale = 1.0f / rms;
        for (int d = 0; d < DIM; d++) {
            x2_norm[d] = x[d] * scale * lw[L].rms_ffn[d];
        }

        // FFN: SwiGLU
        float *h1 = (float*)malloc(cfg->hidden_dim * sizeof(float));
        float *h3 = (float*)malloc(cfg->hidden_dim * sizeof(float));

        // W1 and W3 projections
        cblas_sgemv(CblasRowMajor, CblasNoTrans, cfg->hidden_dim, DIM,
                    1.0f, lw[L].W1, DIM, x2_norm, 1, 0.0f, h1, 1);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, cfg->hidden_dim, DIM,
                    1.0f, lw[L].W3, DIM, x2_norm, 1, 0.0f, h3, 1);
        free(x2_norm);

        // SwiGLU: h1 = silu(h1) * h3
        for (int i = 0; i < cfg->hidden_dim; i++) {
            float silu = h1[i] / (1.0f + expf(-h1[i]));  // silu(x) = x / (1 + exp(-x))
            h1[i] = silu * h3[i];
        }
        free(h3);

        // W2 projection
        float *ffn_out = (float*)malloc(DIM * sizeof(float));
        cblas_sgemv(CblasRowMajor, CblasNoTrans, DIM, cfg->hidden_dim,
                    1.0f, lw[L].W2, cfg->hidden_dim, h1, 1, 0.0f, ffn_out, 1);
        free(h1);

        // Residual connection
        for (int d = 0; d < DIM; d++) {
            x[d] += ffn_out[d];
        }
        free(ffn_out);

        // Update cache position
        cache->cache_pos = pos + 1;
    }

    // Final RMSNorm
    float *x_final = (float*)malloc(DIM * sizeof(float));
    float sum_sq = 0.0f;
    for (int d = 0; d < DIM; d++) {
        sum_sq += x[d] * x[d];
    }
    float rms = sqrtf(sum_sq / DIM + 1e-5f);
    float scale = 1.0f / rms;
    for (int d = 0; d < DIM; d++) {
        x_final[d] = x[d] * scale * rms_final[d];
    }
    free(x);

    // Classifier: logits = embed^T @ x_final
    cblas_sgemv(CblasRowMajor, CblasNoTrans, VOCAB, DIM,
                1.0f, embed, DIM, x_final, 1, 0.0f, logits, 1);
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

        // Note: With KV cache, we use CPU-based attention instead of ANE
        // This avoids the need to recompile ANE kernels for incremental processing
        printf("Using CPU inference with KV cache (no ANE compilation needed)\n\n");

        // Allocate inference buffers
        float *logits = (float*)malloc(cfg.vocab_size * sizeof(float));
        uint16_t *tokens = (uint16_t*)calloc(cfg.seq_len + max_tokens, 2);

        // Initialize with BOS token (assuming token 1 is BOS)
        tokens[0] = 1;
        int n_tokens = prompt_length;

        // Clear all KV caches before generation
        clear_all_kv_caches(acts, cfg.n_layers);

        printf("Generating %d tokens with temperature %.2f (with KV cache)...\n\n", max_tokens, temperature);
        srand48(time(NULL));

        uint64_t t_start = mach_absolute_time();
        double total_fwd_ms = 0, total_sample_ms = 0;

        // Generation loop - process one token at a time with KV cache
        for (int step = 0; step < max_tokens; step++) {
            uint64_t t_step = mach_absolute_time();

            // Current position in sequence
            int pos = n_tokens - 1;
            if (pos >= cfg.seq_len) {
                printf("\nReached maximum sequence length (%d)\n", cfg.seq_len);
                break;
            }

            // Forward pass for current token with KV cache
            uint64_t t_fwd = mach_absolute_time();
            forward_pass_cached(kern, lw, acts, logits, tokens[pos], pos, rms_final, embed, &cfg);
            double fwd_ms = tb_ms(mach_absolute_time() - t_fwd);
            total_fwd_ms += fwd_ms;

            // Sample next token
            uint64_t t_sample = mach_absolute_time();
            int next_token = sample_token(logits, cfg.vocab_size, temperature);
            double sample_ms = tb_ms(mach_absolute_time() - t_sample);
            total_sample_ms += sample_ms;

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
        printf("Forward pass:     %.1f ms (%.1f%%)\n", total_fwd_ms, 100.0 * total_fwd_ms / total_ms);
        printf("Sampling:         %.1f ms (%.1f%%)\n", total_sample_ms, 100.0 * total_sample_ms / total_ms);

        // Cleanup
        for (int L = 0; L < cfg.n_layers; L++) {
            layer_weights_free(&lw[L]);
            layer_acts_free(&acts[L]);
        }
        free(lw);
        free(acts);
        free(kern);
        free(rms_final);
        free(embed);
        free(logits);
        free(tokens);

        printf("\nDone!\n");
    }
    return 0;
}
