// batch_inference.m — Batch inference demo for multiple prompts
#define ACCELERATE_NEW_LAPACK
#include "../include/model_config.h"
#include "../include/model_io.h"
#include "../include/ane_compiler.h"
#include "../include/tokenizer.h"
#include <time.h>

// Main batch inference
int main(int argc, char *argv[]) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        mach_timebase_info(&g_tb);

        // Parse args
        const char *model_path = "stories15M.bin";
        const char *tokenizer_path = "tokenizer.bin";
        const char *prompts_file = "test_prompts.txt";
        int batch_size = 4;
        int max_tokens = 20;
        float temperature = 0.9f;

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--model") == 0 && i+1 < argc) model_path = argv[++i];
            else if (strcmp(argv[i], "--tokenizer") == 0 && i+1 < argc) tokenizer_path = argv[++i];
            else if (strcmp(argv[i], "--prompts") == 0 && i+1 < argc) prompts_file = argv[++i];
            else if (strcmp(argv[i], "--batch-size") == 0 && i+1 < argc) batch_size = atoi(argv[++i]);
            else if (strcmp(argv[i], "--tokens") == 0 && i+1 < argc) max_tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i+1 < argc) temperature = atof(argv[++i]);
            else if (strcmp(argv[i], "--help") == 0) {
                printf("Usage: %s [options]\n", argv[0]);
                printf("  --model <path>       Model file (llama2.c format)\n");
                printf("  --tokenizer <path>   Tokenizer file (default: tokenizer.bin)\n");
                printf("  --prompts <path>     File with prompts (one per line)\n");
                printf("  --batch-size <n>     Batch size (default: 4)\n");
                printf("  --tokens <n>         Tokens to generate per prompt (default: 20)\n");
                printf("  --temp <f>           Temperature (default: 0.9)\n");
                printf("  --help               Show this help\n");
                return 0;
            }
        }

        printf("=== Batch ANE Inference ===\n\n");

        // Load model configuration
        ModelConfig cfg;
        if (!load_model_config(&cfg, model_path)) {
            printf("ERROR: Failed to read model config from %s\n", model_path);
            return 1;
        }

        print_model_info(&cfg);

        // Load tokenizer
        Tokenizer tokenizer;
        printf("Loading tokenizer from %s...\n", tokenizer_path);
        if (!build_tokenizer(&tokenizer, tokenizer_path, cfg.vocab_size)) {
            printf("ERROR: Failed to build tokenizer\n");
            return 1;
        }
        printf("Tokenizer loaded\n\n");

        // Read prompts from file
        FILE *fp = fopen(prompts_file, "r");
        if (!fp) {
            printf("ERROR: Could not open prompts file: %s\n", prompts_file);
            return 1;
        }

        char **prompts = (char**)malloc(batch_size * sizeof(char*));
        int actual_batch_size = 0;
        char line[1024];

        printf("Reading prompts from %s...\n", prompts_file);
        while (actual_batch_size < batch_size && fgets(line, sizeof(line), fp)) {
            // Remove newline
            line[strcspn(line, "\n")] = 0;
            if (strlen(line) > 0) {
                prompts[actual_batch_size] = strdup(line);
                printf("  [%d]: %s\n", actual_batch_size, prompts[actual_batch_size]);
                actual_batch_size++;
            }
        }
        fclose(fp);

        if (actual_batch_size == 0) {
            printf("ERROR: No prompts found in file\n");
            return 1;
        }

        printf("\nProcessing %d prompts in batch...\n\n", actual_batch_size);
        batch_size = actual_batch_size;

        // Allocate per-layer structures
        LayerWeights *lw = (LayerWeights*)malloc(cfg.n_layers * sizeof(LayerWeights));
        BatchedLayerActs *acts = (BatchedLayerActs*)malloc(cfg.n_layers * sizeof(BatchedLayerActs));
        LayerKernels *kern = (LayerKernels*)malloc(cfg.n_layers * sizeof(LayerKernels));

        for (int L = 0; L < cfg.n_layers; L++) {
            lw[L] = layer_weights_alloc(&cfg);
            acts[L] = batched_layer_acts_alloc(&cfg, batch_size);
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

        // Allocate batch manager
        int max_seq_len = cfg.seq_len + max_tokens;
        BatchManager bm = batch_manager_alloc(batch_size, max_seq_len);

        // Encode all prompts
        printf("Encoding prompts...\n");
        for (int b = 0; b < batch_size; b++) {
            int n_tokens = 0;
            int max_prompt_tokens = (int)(strlen(prompts[b]) * 2 + 10);
            int *prompt_tokens = (int*)malloc(max_prompt_tokens * sizeof(int));

            if (!encode(&tokenizer, prompts[b], 1, 0, prompt_tokens, max_prompt_tokens, &n_tokens)) {
                printf("ERROR: Failed to encode prompt %d\n", b);
                continue;
            }

            printf("  [%d]: \"%s\" → %d tokens\n", b, prompts[b], n_tokens);

            for (int i = 0; i < n_tokens; i++) {
                bm.sequences[b].tokens[i] = (uint16_t)prompt_tokens[i];
            }
            bm.sequences[b].n_tokens = n_tokens;
            free(prompt_tokens);
        }
        printf("\n");

        // Clear all KV caches
        clear_all_batched_kv_caches(acts, cfg.n_layers);

        // Allocate inference buffers
        float *logits_batch = (float*)malloc(batch_size * cfg.vocab_size * sizeof(float));
        uint16_t *current_tokens = (uint16_t*)malloc(batch_size * sizeof(uint16_t));
        int *positions = (int*)malloc(batch_size * sizeof(int));

        // Prefill phase: process all prompt tokens to populate KV cache
        // We need to process each sequence's prompt independently since they have different lengths
        printf("Prefill phase: processing prompt tokens...\n");
        int total_prefill_tokens = 0;

        // Track current prefill position for each sequence
        int *prefill_pos = (int*)calloc(batch_size, sizeof(int));
        int max_prompt_len = 0;
        for (int b = 0; b < batch_size; b++) {
            if (bm.sequences[b].n_tokens - 1 > max_prompt_len) {
                max_prompt_len = bm.sequences[b].n_tokens - 1;
            }
        }

        // Process prompts step by step
        for (int step = 0; step < max_prompt_len; step++) {
            // Prepare batch for this step
            for (int b = 0; b < batch_size; b++) {
                if (prefill_pos[b] < bm.sequences[b].n_tokens - 1) {
                    current_tokens[b] = bm.sequences[b].tokens[prefill_pos[b]];
                    positions[b] = prefill_pos[b];
                } else {
                    // This sequence is done with prefill, use dummy values
                    current_tokens[b] = 0;
                    positions[b] = -1; // Mark as inactive
                }
            }

            // Process batch (batched_attention will skip sequences with pos=-1)
            batched_forward_pass_cached(kern, lw, acts, logits_batch, current_tokens,
                                       positions, batch_size, rms_final, embed, &cfg);

            // Advance positions for active sequences
            for (int b = 0; b < batch_size; b++) {
                if (prefill_pos[b] < bm.sequences[b].n_tokens - 1) {
                    prefill_pos[b]++;
                    total_prefill_tokens++;
                }
            }
        }

        free(prefill_pos);
        printf("Prefill complete (%d tokens processed)\n\n", total_prefill_tokens);

        printf("Generating %d tokens per sequence...\n\n", max_tokens);
        srand48(time(NULL));

        uint64_t t_start = mach_absolute_time();

        // Generation loop
        for (int step = 0; step < max_tokens && bm.active_count > 0; step++) {
            // Prepare current tokens and positions for active sequences
            for (int b = 0; b < batch_size; b++) {
                if (!bm.sequences[b].done) {
                    positions[b] = bm.sequences[b].n_tokens - 1;
                    current_tokens[b] = bm.sequences[b].tokens[positions[b]];
                }
            }

            // Batched forward pass
            batched_forward_pass_cached(kern, lw, acts, logits_batch, current_tokens,
                                       positions, batch_size, rms_final, embed, &cfg);

            // Sample and update each sequence
            for (int b = 0; b < batch_size; b++) {
                if (bm.sequences[b].done) continue;

                // Sample next token
                float *logits = logits_batch + b * cfg.vocab_size;
                int next_token = sample_token(logits, cfg.vocab_size, temperature);

                // Append token
                bm.sequences[b].tokens[bm.sequences[b].n_tokens++] = next_token;

                // Check for EOS
                if (next_token == EOS_TOKEN_ID) {
                    bm.sequences[b].done = true;
                    bm.active_count--;
                }
            }
        }

        double total_ms = tb_ms(mach_absolute_time() - t_start);

        printf("=== Generation Complete ===\n\n");
        printf("Total time: %.1f ms\n", total_ms);
        printf("Time per sequence: %.1f ms\n", total_ms / batch_size);
        printf("Throughput: %.1f tokens/sec\n\n", (batch_size * max_tokens) / (total_ms / 1000.0));

        // Print results
        printf("=== Results ===\n\n");
        for (int b = 0; b < batch_size; b++) {
            printf("[Sequence %d]: ", b);

            // Decode tokens
            for (int i = 0; i < bm.sequences[b].n_tokens; i++) {
                const char *piece = decode(&tokenizer, i > 0 ? bm.sequences[b].tokens[i-1] : 0,
                                          bm.sequences[b].tokens[i]);
                safe_printf(piece);
            }
            printf("\n\n");
        }

        // Cleanup
        for (int L = 0; L < cfg.n_layers; L++) {
            layer_weights_free(&lw[L]);
            batched_layer_acts_free(&acts[L]);
        }
        free(lw);
        free(acts);
        free(kern);
        free(rms_final);
        free(embed);
        free(logits_batch);
        free(current_tokens);
        free(positions);
        batch_manager_free(&bm);
        free_tokenizer(&tokenizer);

        for (int b = 0; b < batch_size; b++) {
            free(prompts[b]);
        }
        free(prompts);

        printf("Done!\n");
    }
    return 0;
}
