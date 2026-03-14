// main.m — Dynamic ANE inference for any Llama-2 architecture model
#define ACCELERATE_NEW_LAPACK
#include "../include/model_config.h"
#include "../include/model_io.h"
#include "../include/ane_compiler.h"
#include "../include/tokenizer.h"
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

// Helper: Write FP32 tensor to IOSurface (ANE expects FP32 input)
static void write_iosurface_fp32(IOSurfaceRef surf, const float *data, int dim, int seq) {
    IOSurfaceLock(surf, 0, NULL);
    float *buf = (float*)IOSurfaceGetBaseAddress(surf);
    memcpy(buf, data, dim * seq * sizeof(float));
    IOSurfaceUnlock(surf, 0, NULL);
}

// Helper: Read FP32 tensor from IOSurface
static void read_iosurface_fp32(IOSurfaceRef surf, float *data, int dim, int seq) {
    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
    float *buf = (float*)IOSurfaceGetBaseAddress(surf);
    memcpy(data, buf, dim * seq * sizeof(float));
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
}

// ANE-based forward pass for full sequence (used for prefill)
static void forward_pass_ane(LayerKernels *kern, LayerWeights *lw,
                             float *output, const float *input,
                             const ModelConfig *cfg, int seq_len) {
    int DIM = cfg->dim;

    float *x = (float*)malloc(DIM * seq_len * sizeof(float));
    memcpy(x, input, DIM * seq_len * sizeof(float));

    for (int L = 0; L < cfg->n_layers; L++) {
        // Attention pass
        write_iosurface_fp32(kern[L].fwdAttn->ioIn, x, DIM, seq_len);
        ane_eval(kern[L].fwdAttn);

        float *attn_out = (float*)malloc(DIM * seq_len * sizeof(float));
        read_iosurface_fp32(kern[L].fwdAttn->ioOut, attn_out, DIM, seq_len);

        // Residual connection
        for (int i = 0; i < DIM * seq_len; i++) {
            x[i] += attn_out[i];
        }
        free(attn_out);

        // FFN pass
        write_iosurface_fp32(kern[L].fwdFFN->ioIn, x, DIM, seq_len);
        ane_eval(kern[L].fwdFFN);

        float *ffn_out = (float*)malloc(DIM * seq_len * sizeof(float));
        read_iosurface_fp32(kern[L].fwdFFN->ioOut, ffn_out, DIM, seq_len);

        // Residual connection
        for (int i = 0; i < DIM * seq_len; i++) {
            x[i] += ffn_out[i];
        }
        free(ffn_out);
    }

    memcpy(output, x, DIM * seq_len * sizeof(float));
    free(x);
}

// Forward pass for single token with KV cache (CPU-based)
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

    for (int L = 0; L < cfg->n_layers; L++) {
        LayerActs *ac = &acts[L];
        KVCache *cache = &ac->kv_cache;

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

        float *att_out = (float*)malloc(DIM * sizeof(float));
        attention_with_cache(att_out, x_norm, &lw[L], cache, pos, cfg);
        free(x_norm);

        for (int d = 0; d < DIM; d++) {
            x[d] += att_out[d];
        }
        free(att_out);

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

        float *h1 = (float*)malloc(cfg->hidden_dim * sizeof(float));
        float *h3 = (float*)malloc(cfg->hidden_dim * sizeof(float));

        cblas_sgemv(CblasRowMajor, CblasNoTrans, cfg->hidden_dim, DIM,
                    1.0f, lw[L].W1, DIM, x2_norm, 1, 0.0f, h1, 1);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, cfg->hidden_dim, DIM,
                    1.0f, lw[L].W3, DIM, x2_norm, 1, 0.0f, h3, 1);
        free(x2_norm);

        for (int i = 0; i < cfg->hidden_dim; i++) {
            float silu = h1[i] / (1.0f + expf(-h1[i]));
            h1[i] = silu * h3[i];
        }
        free(h3);

        float *ffn_out = (float*)malloc(DIM * sizeof(float));
        cblas_sgemv(CblasRowMajor, CblasNoTrans, DIM, cfg->hidden_dim,
                    1.0f, lw[L].W2, cfg->hidden_dim, h1, 1, 0.0f, ffn_out, 1);
        free(h1);

        for (int d = 0; d < DIM; d++) {
            x[d] += ffn_out[d];
        }
        free(ffn_out);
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
        const char *tokenizer_path = "tokenizer.bin";
        const char *prompt_text = NULL;
        int max_tokens = 100;
        float temperature = 1.0f;
        int prompt_length = 1;  // Start with BOS token

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i+1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--tokenizer") == 0 && i+1 < argc) tokenizer_path = argv[++i];
            else if (strcmp(argv[i], "--prompt") == 0 && i+1 < argc) prompt_text = argv[++i];
            else if (strcmp(argv[i], "--tokens") == 0 && i+1 < argc) max_tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i+1 < argc) temperature = atof(argv[++i]);
            else if (strcmp(argv[i], "--help") == 0) {
                printf("Usage: %s [options]\n", argv[0]);
                printf("  --model <path>      Model file (llama2.c format)\n");
                printf("  --tokenizer <path>  Tokenizer file (default: tokenizer.bin)\n");
                printf("  --prompt <text>     Text prompt to start generation\n");
                printf("  --tokens <n>        Number of tokens to generate (default: 100)\n");
                printf("  --temp <f>          Sampling temperature (default: 1.0)\n");
                printf("  --help              Show this help\n");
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

        // Compile ANE kernels for all layers
        printf("Compiling ANE kernels for %d layers...\n", cfg.n_layers);
        uint64_t compile_start = mach_absolute_time();

        bool use_ane = true;
        for (int L = 0; L < cfg.n_layers; L++) {
            if (!compile_layer_inference(&kern[L], &lw[L], &cfg)) {
                printf("WARNING: Failed to compile ANE kernels for layer %d\n", L);
                use_ane = false;
                break;
            }
            if ((L + 1) % 4 == 0 || L == cfg.n_layers - 1) {
                printf("  Compiled %d/%d layers...\n", L + 1, cfg.n_layers);
            }
        }

        if (use_ane) {
            double compile_time = tb_ms(mach_absolute_time() - compile_start);
            printf("ANE kernels compiled successfully in %.1fms (%.1fms/layer)\n\n",
                   compile_time, compile_time / cfg.n_layers);
            printf("Strategy: ANE for prefill, CPU+KV cache for incremental generation\n\n");
        } else {
            printf("Falling back to CPU-only inference with KV cache\n\n");
        }

        // Load tokenizer if using text prompts
        Tokenizer tokenizer;
        int use_tokenizer = 0;
        if (prompt_text != NULL) {
            // Validate prompt length
            size_t prompt_len = strlen(prompt_text);
            if (prompt_len == 0) {
                printf("ERROR: Empty prompt provided\n");
                return 1;
            }
            if (prompt_len > MAX_PROMPT_LENGTH) {
                printf("ERROR: Prompt too long (%zu chars, max %d)\n", prompt_len, MAX_PROMPT_LENGTH);
                return 1;
            }

            printf("Loading tokenizer from %s...\n", tokenizer_path);
            if (!build_tokenizer(&tokenizer, tokenizer_path, cfg.vocab_size)) {
                printf("ERROR: Failed to build tokenizer\n");
                return 1;
            }
            printf("Tokenizer loaded\n\n");
            use_tokenizer = 1;
        }

        // Allocate inference buffers
        float *logits = (float*)malloc(cfg.vocab_size * sizeof(float));
        uint16_t *tokens = (uint16_t*)calloc(cfg.seq_len + max_tokens, 2);

        // Initialize tokens
        int n_tokens = 0;
        if (prompt_text != NULL) {
            printf("Encoding prompt: \"%s\"\n", prompt_text);

            // Allocate conservatively: worst case is ~2x chars for BPE + BOS/EOS
            size_t prompt_len = strlen(prompt_text);
            int max_prompt_tokens = (int)(prompt_len * 2 + 10);
            int *prompt_tokens = (int*)malloc(max_prompt_tokens * sizeof(int));
            if (!prompt_tokens) {
                printf("ERROR: Out of memory allocating prompt token buffer\n");
                if (use_tokenizer) free_tokenizer(&tokenizer);
                return 1;
            }

            if (!encode(&tokenizer, prompt_text, 1, 0, prompt_tokens, max_prompt_tokens, &n_tokens)) {
                printf("ERROR: Failed to encode prompt\n");
                free(prompt_tokens);
                if (use_tokenizer) free_tokenizer(&tokenizer);
                return 1;
            }
            printf("Prompt encoded to %d tokens\n\n", n_tokens);

            for (int i = 0; i < n_tokens; i++) {
                tokens[i] = (uint16_t)prompt_tokens[i];
            }
            free(prompt_tokens);

            printf("Prompt: ");
            for (int i = 0; i < n_tokens; i++) {
                const char *piece = decode(&tokenizer, i > 0 ? tokens[i-1] : 0, tokens[i]);
                safe_printf(piece);
            }
            printf("\n\n");
        } else {
            tokens[0] = 1;
            n_tokens = 1;
        }

        prompt_length = n_tokens;

        // Clear all KV caches before generation
        clear_all_kv_caches(acts, cfg.n_layers);

        // Prefill phase: process all prompt tokens to populate KV cache
        if (n_tokens > 1) {
            printf("Processing prompt tokens (prefill)...\n");

            // Use ANE for prefill if available and prompt fits in sequence length
            if (use_ane && n_tokens <= cfg.seq_len) {
                printf("Using ANE for prefill (%d tokens)...\n", n_tokens - 1);
                uint64_t prefill_start = mach_absolute_time();

                // Build input tensor: embed all prompt tokens
                float *prefill_input = (float*)malloc(cfg.dim * n_tokens * sizeof(float));
                for (int pos = 0; pos < n_tokens - 1; pos++) {
                    for (int d = 0; d < cfg.dim; d++) {
                        prefill_input[pos * cfg.dim + d] = embed[tokens[pos] * cfg.dim + d];
                    }
                }

                // Run ANE forward pass
                float *prefill_output = (float*)malloc(cfg.dim * n_tokens * sizeof(float));
                forward_pass_ane(kern, lw, prefill_output, prefill_input, &cfg, n_tokens - 1);

                // Extract KV cache from ANE outputs (TODO: implement KV extraction)
                // For now, fallback to CPU for KV cache population
                for (int pos = 0; pos < n_tokens - 1; pos++) {
                    forward_pass_cached(kern, lw, acts, logits, tokens[pos], pos, rms_final, embed, &cfg);
                }

                free(prefill_input);
                free(prefill_output);

                double prefill_time = tb_ms(mach_absolute_time() - prefill_start);
                printf("ANE prefill complete in %.1fms (%.1fms/token)\n\n",
                       prefill_time, prefill_time / (n_tokens - 1));
            } else {
                // CPU prefill
                for (int pos = 0; pos < n_tokens - 1; pos++) {
                    forward_pass_cached(kern, lw, acts, logits, tokens[pos], pos, rms_final, embed, &cfg);
                }
                printf("CPU prefill complete (%d tokens processed)\n\n", n_tokens - 1);
            }
        }

        if (use_tokenizer) {
            printf("Generating %d tokens with temperature %.2f...\n\n", max_tokens, temperature);
        } else {
            printf("Generating %d tokens with temperature %.2f (token IDs only)...\n\n", max_tokens, temperature);
        }
        srand48(time(NULL));

        uint64_t t_start = mach_absolute_time();
        double total_fwd_ms = 0, total_sample_ms = 0;

        // Generation loop - process one token at a time with KV cache
        // Note: Sliding window cache allows unlimited sequence length
        for (int step = 0; step < max_tokens; step++) {
            uint64_t t_step = mach_absolute_time();

            int pos = n_tokens - 1;

            uint64_t t_fwd = mach_absolute_time();
            forward_pass_cached(kern, lw, acts, logits, tokens[pos], pos, rms_final, embed, &cfg);
            double fwd_ms = tb_ms(mach_absolute_time() - t_fwd);
            total_fwd_ms += fwd_ms;

            if (pos == cfg.seq_len) {
                printf("\n→ Sliding window mode activated (cache size: %d tokens)\n\n", cfg.seq_len);
            }

            // Sample next token
            uint64_t t_sample = mach_absolute_time();
            int next_token = sample_token(logits, cfg.vocab_size, temperature);
            double sample_ms = tb_ms(mach_absolute_time() - t_sample);
            total_sample_ms += sample_ms;

            double step_ms = tb_ms(mach_absolute_time() - t_step);

            // Append token
            tokens[n_tokens++] = next_token;

            // Print output
            if (use_tokenizer) {
                const char *piece = decode(&tokenizer, tokens[n_tokens - 2], next_token);
                safe_printf(piece);
                fflush(stdout);
            } else {
                if (step % 10 == 0 || step < 5) {
                    printf("Step %3d: token=%5d (%.1fms total, %.1fms fwd, %.1fms sample)\n",
                           step, next_token, step_ms, fwd_ms, sample_ms);
                } else if (step % 50 == 49) {
                    printf("...\n");
                }
            }

            // Stop on EOS (assuming token 2 is EOS)
            if (next_token == 2) {
                if (use_tokenizer) {
                    printf("\n");
                } else {
                    printf("\nGeneration stopped (EOS token)\n");
                }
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
            if (use_ane) {
                free_layer_kernels(&kern[L]);
            }
        }
        free(lw);
        free(acts);
        free(kern);
        free(rms_final);
        free(embed);
        free(logits);
        free(tokens);

        // Free tokenizer if it was loaded
        if (use_tokenizer) {
            free_tokenizer(&tokenizer);
        }

        printf("\nDone!\n");
    }
    return 0;
}
