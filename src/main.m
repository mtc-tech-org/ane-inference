// main.m — ANE inference for transformer models
#include "../include/stories_io.h"
#include "../include/stories_mil.h"
#include "../include/stories_cpu_ops.h"
#include <time.h>

#define MODEL_PATH "stories110M.bin"

// ===== Weight loading from llama2.c format =====
static bool load_model(LayerWeights *lw, float *rms_final, float *embed, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("Cannot open %s\n", path); return false; }

    Llama2Config cfg;
    fread(&cfg, sizeof(cfg), 1, f);
    printf("Model: dim=%d hidden=%d layers=%d heads=%d vocab=%d seq=%d\n",
           cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, abs(cfg.vocab_size), cfg.seq_len);

    if (cfg.dim != DIM || cfg.hidden_dim != HIDDEN || cfg.n_layers != NLAYERS) {
        printf("ERROR: Config mismatch! Expected dim=%d hidden=%d layers=%d\n", DIM, HIDDEN, NLAYERS);
        fclose(f); return false;
    }

    int V = abs(cfg.vocab_size);
    fread(embed, 4, V * DIM, f);

    // Load weights layer by layer
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].rms_att, 4, DIM, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].Wq, 4, WQ_SZ, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].Wk, 4, WQ_SZ, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].Wv, 4, WQ_SZ, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].Wo, 4, WO_SZ, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].rms_ffn, 4, DIM, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].W1, 4, W1_SZ, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].W2, 4, W2_SZ, f);
    for (int L = 0; L < NLAYERS; L++) fread(lw[L].W3, 4, W3_SZ, f);
    fread(rms_final, 4, DIM, f);

    fclose(f);
    printf("Loaded pretrained weights\n");
    return true;
}

// ===== Compile forward-only kernels for one layer =====
static bool compile_layer_inference(LayerKernels *lk, LayerWeights *w) {
    // Forward attention kernel (includes RMSNorm1)
    lk->fwdAttn = compile_kern_mil_w(gen_sdpa_fwd_taps(), (@{
        @"@model_path/weights/rms1.bin": @{@"offset":@0, @"data":build_blob(w->rms_att,1,DIM)},
        @"@model_path/weights/wq.bin": @{@"offset":@0, @"data":build_blob(w->Wq,DIM,DIM)},
        @"@model_path/weights/wk.bin": @{@"offset":@0, @"data":build_blob(w->Wk,DIM,DIM)},
        @"@model_path/weights/wv.bin": @{@"offset":@0, @"data":build_blob(w->Wv,DIM,DIM)},
        @"@model_path/weights/wo.bin": @{@"offset":@0, @"data":build_blob(w->Wo,DIM,DIM)},
        @"@model_path/weights/mask.bin": @{@"offset":@0, @"data":get_mask_blob()},
    }), DIM*SEQ*2, 6*DIM*SEQ*2);

    // Forward FFN kernel (includes RMSNorm2)
    lk->fwdFFN = compile_kern_mil_w(gen_ffn_fwd_taps(), (@{
        @"@model_path/weights/rms2.bin": @{@"offset":@0, @"data":build_blob(w->rms_ffn,1,DIM)},
        @"@model_path/weights/w1.bin": @{@"offset":@0, @"data":build_blob(w->W1,HIDDEN,DIM)},
        @"@model_path/weights/w3.bin": @{@"offset":@0, @"data":build_blob(w->W3,HIDDEN,DIM)},
        @"@model_path/weights/w2.bin": @{@"offset":@0, @"data":build_blob(w->W2,DIM,HIDDEN)},
    }), DIM*SEQ*2, (2*DIM+3*HIDDEN)*SEQ*2);

    return lk->fwdAttn && lk->fwdFFN;
}

static void free_layer_kernels(LayerKernels *lk) {
    free_kern(lk->fwdAttn);
    free_kern(lk->fwdFFN);
    lk->fwdAttn = lk->fwdFFN = NULL;
}

// ===== Token sampling =====
static int sample_token(float *logits, int vocab_size, float temperature) {
    // Find max for numerical stability
    float max_logit = -1e9f;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    // Softmax with temperature
    float sum = 0;
    for (int i = 0; i < vocab_size; i++) {
        logits[i] = expf((logits[i] - max_logit) / temperature);
        sum += logits[i];
    }

    // Sample from distribution
    float rand_val = (float)drand48() * sum;
    float cumsum = 0;
    for (int i = 0; i < vocab_size; i++) {
        cumsum += logits[i];
        if (cumsum >= rand_val) return i;
    }
    return vocab_size - 1;
}

// ===== Forward pass =====
static void forward_pass(LayerKernels *kern, LayerWeights *lw, LayerActs *acts,
                         float *x_cur, float *rms_final, float *embed, float *logits,
                         uint16_t *input_tokens) {
    // Embedding lookup
    embed_lookup(x_cur, embed, input_tokens, DIM, SEQ);

    // Process each layer
    for (int L = 0; L < NLAYERS; L++) {
        LayerActs *ac = &acts[L];

        // Attention forward
        io_write_fp16(kern[L].fwdAttn->ioIn, x_cur, DIM, SEQ);
        ane_eval(kern[L].fwdAttn);
        io_read_fp16(kern[L].fwdAttn->ioOut, ac->o_out, 0, DIM, SEQ);

        // Residual connection
        vDSP_vadd(x_cur, 1, ac->o_out, 1, ac->x2, 1, (vDSP_Length)(SEQ*DIM));

        // FFN forward
        io_write_fp16(kern[L].fwdFFN->ioIn, ac->x2, DIM, SEQ);
        ane_eval(kern[L].fwdFFN);
        io_read_fp16(kern[L].fwdFFN->ioOut, ac->ffn_out, 0, DIM, SEQ);

        // Residual connection
        vDSP_vadd(ac->x2, 1, ac->ffn_out, 1, x_cur, 1, (vDSP_Length)(SEQ*DIM));
    }

    // Final RMSNorm
    float *x_final = (float*)malloc(SEQ*DIM*4);
    rmsnorm(x_final, x_cur, rms_final, DIM, SEQ);

    // Classifier: logits = embed^T @ x_final
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                VOCAB, SEQ, DIM, 1.0f,
                embed, DIM, x_final, SEQ, 0.0f, logits, SEQ);

    free(x_final);
}

// ===== Main =====
int main(int argc, char *argv[]) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        ane_init();
        mach_timebase_info(&g_tb);

        // Parse args
        const char *model_path = MODEL_PATH;
        int max_tokens = 100;
        float temperature = 1.0f;

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i+1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--tokens") == 0 && i+1 < argc) max_tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i+1 < argc) temperature = atof(argv[++i]);
        }

        printf("=== ANE Inference: Stories110M ===\n");
        printf("dim=%d hidden=%d heads=%d seq=%d vocab=%d layers=%d\n\n",
               DIM, HIDDEN, HEADS, SEQ, VOCAB, NLAYERS);

        // Allocate weights and activations
        LayerWeights lw[NLAYERS];
        LayerActs acts[NLAYERS];
        LayerKernels kern[NLAYERS];

        for (int L = 0; L < NLAYERS; L++) {
            lw[L] = layer_weights_alloc();
            acts[L] = layer_acts_alloc();
            memset(&kern[L], 0, sizeof(LayerKernels));
        }

        float *rms_final = (float*)malloc(DIM*4);
        float *embed = (float*)malloc(VOCAB*DIM*4);

        // Load model weights
        if (!load_model(lw, rms_final, embed, model_path)) {
            return 1;
        }

        // Compile all layers (once for inference)
        printf("Compiling ANE kernels...\n");
        uint64_t t_compile = mach_absolute_time();

        for (int L = 0; L < NLAYERS; L++) {
            printf("  Layer %d/%d\r", L+1, NLAYERS);
            fflush(stdout);
            if (!compile_layer_inference(&kern[L], &lw[L])) {
                printf("\nCompile failed at layer %d\n", L);
                return 1;
            }
        }

        double compile_ms = tb_ms(mach_absolute_time() - t_compile);
        printf("Compiled %d kernels in %.0fms\n\n", NLAYERS*2, compile_ms);

        // Allocate buffers
        float *x_cur = (float*)malloc(SEQ*DIM*4);
        float *logits = (float*)malloc(SEQ*VOCAB*4);
        uint16_t *tokens = (uint16_t*)calloc(SEQ + max_tokens, 2);

        // Initialize with BOS token
        tokens[0] = 1;  // BOS
        int n_tokens = 1;

        printf("Generating text...\n");
        srand48(time(NULL));

        // Generation loop
        for (int step = 0; step < max_tokens; step++) {
            uint64_t t0 = mach_absolute_time();

            // Prepare input window
            int start = (n_tokens > SEQ) ? n_tokens - SEQ : 0;
            int actual_len = n_tokens - start;
            uint16_t *input_tokens = tokens + start;

            // Pad if needed
            uint16_t padded[SEQ];
            if (actual_len < SEQ) {
                memset(padded, 0, SEQ * 2);
                memcpy(padded + SEQ - actual_len, input_tokens, actual_len * 2);
                input_tokens = padded;
            }

            // Forward pass
            forward_pass(kern, lw, acts, x_cur, rms_final, embed, logits, input_tokens);

            // Sample next token from last position
            int last_pos = (actual_len == SEQ) ? SEQ - 1 : actual_len - 1;
            int next_token = sample_token(logits + last_pos*VOCAB, VOCAB, temperature);

            double step_ms = tb_ms(mach_absolute_time() - t0);

            // Append token
            tokens[n_tokens++] = next_token;
            printf("token %d: %d (%.1fms)\n", step, next_token, step_ms);

            // Stop on EOS
            if (next_token == 2) break;
        }

        printf("\nGeneration complete!\n");

        // Cleanup
        for (int L = 0; L < NLAYERS; L++) {
            free_layer_kernels(&kern[L]);
            layer_weights_free(&lw[L]);
            layer_acts_free(&acts[L]);
        }
        free(rms_final);
        free(embed);
        free(x_cur);
        free(logits);
        free(tokens);
    }
    return 0;
}
