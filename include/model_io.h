// model_io.h — Model loading and I/O utilities (dynamic config version)
#pragma once
#include "model_config.h"

// Load model weights from llama2.c format file
static bool load_model_weights(LayerWeights *lw, float *rms_final, float *embed,
                                const char *path, const ModelConfig *cfg) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("Cannot open %s\n", path);
        return false;
    }

    // Skip header (already read in load_model_config)
    Llama2Header hdr;
    fread(&hdr, sizeof(hdr), 1, f);

    int V = cfg->vocab_size;
    int D = cfg->dim;
    int H = cfg->hidden_dim;

    // Read embedding
    fread(embed, 4, V * D, f);

    // Read weights layer by layer (llama2.c format)
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].rms_att, 4, D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].Wq, 4, D*D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].Wk, 4, D*D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].Wv, 4, D*D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].Wo, 4, D*D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].rms_ffn, 4, D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].W1, 4, H*D, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].W2, 4, D*H, f);
    for (int L = 0; L < cfg->n_layers; L++) fread(lw[L].W3, 4, H*D, f);
    fread(rms_final, 4, D, f);

    // If classifier is separate, read it (not shared with embedding)
    // For now, we always use shared embedding as classifier

    fclose(f);
    return true;
}

// IOSurface I/O helpers - write FP32 to FP16 IOSurface
__attribute__((unused))
static void io_write_fp16(IOSurfaceRef surf, const float *data, int channels, int spatial) {
    IOSurfaceLock(surf, 0, NULL);
    _Float16 *dst = (_Float16*)IOSurfaceGetBaseAddress(surf);

    // Convert to channel-first layout [channels, spatial] and FP32->FP16
    for (int c = 0; c < channels; c++) {
        for (int s = 0; s < spatial; s++) {
            dst[c * spatial + s] = (_Float16)data[c * spatial + s];
        }
    }

    IOSurfaceUnlock(surf, 0, NULL);
}

// IOSurface I/O helpers - read FP16 from IOSurface to FP32
__attribute__((unused))
static void io_read_fp16(IOSurfaceRef surf, float *data, int offset_ch, int channels, int spatial) {
    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
    _Float16 *src = (_Float16*)IOSurfaceGetBaseAddress(surf);
    src += offset_ch * spatial;

    // Convert from channel-first layout and FP16->FP32
    for (int c = 0; c < channels; c++) {
        for (int s = 0; s < spatial; s++) {
            data[c * spatial + s] = (float)src[c * spatial + s];
        }
    }

    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
}

// Copy between IOSurfaces
__attribute__((unused))
static void io_copy(IOSurfaceRef dst, int dst_offset_ch, IOSurfaceRef src, int src_offset_ch,
                   int channels, int spatial) {
    IOSurfaceLock(dst, 0, NULL);
    IOSurfaceLock(src, kIOSurfaceLockReadOnly, NULL);

    _Float16 *d = (_Float16*)IOSurfaceGetBaseAddress(dst);
    _Float16 *s = (_Float16*)IOSurfaceGetBaseAddress(src);

    d += dst_offset_ch * spatial;
    s += src_offset_ch * spatial;

    memcpy(d, s, channels * spatial * sizeof(_Float16));

    IOSurfaceUnlock(src, kIOSurfaceLockReadOnly, NULL);
    IOSurfaceUnlock(dst, 0, NULL);
}

// Embedding lookup - convert token IDs to embeddings
__attribute__((unused))
static void embed_lookup(float *output, const float *embed_table,
                        const uint16_t *tokens, int dim, int seq_len) {
    // Output: [dim, seq_len] channel-first
    for (int s = 0; s < seq_len; s++) {
        int token_id = tokens[s];
        for (int d = 0; d < dim; d++) {
            output[d * seq_len + s] = embed_table[token_id * dim + d];
        }
    }
}

// RMSNorm - CPU implementation
__attribute__((unused))
static void rmsnorm(float *out, const float *x, const float *weight, int dim, int seq_len) {
    // Input/output: [dim, seq_len] channel-first
    for (int s = 0; s < seq_len; s++) {
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; d++) {
            float val = x[d * seq_len + s];
            sum_sq += val * val;
        }
        float rms = sqrtf(sum_sq / dim + 1e-5f);
        float scale = 1.0f / rms;

        for (int d = 0; d < dim; d++) {
            out[d * seq_len + s] = x[d * seq_len + s] * scale * weight[d];
        }
    }
}

// Rotary Position Embedding (RoPE) - apply to Q and K
static void apply_rope(float *q, float *k, int pos, int dim, int head_dim, int n_heads) {
    for (int h = 0; h < n_heads; h++) {
        for (int i = 0; i < head_dim; i += 2) {
            int head_offset = h * head_dim;
            // i already steps by 2, so i/head_dim is the standard 2k/head_dim
            // exponent for pair k (matches llama2.c)
            float freq = 1.0f / powf(10000.0f, (float)i / (float)head_dim);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);

            int idx = head_offset + i;
            float q0 = q[idx];
            float q1 = q[idx + 1];
            q[idx] = q0 * fcr - q1 * fci;
            q[idx + 1] = q0 * fci + q1 * fcr;

            float k0 = k[idx];
            float k1 = k[idx + 1];
            k[idx] = k0 * fcr - k1 * fci;
            k[idx + 1] = k0 * fci + k1 * fcr;
        }
    }
}

// Multi-head attention with KV cache
static void attention_with_cache(float *output, const float *input,
                                 LayerWeights *w, KVCache *cache,
                                 int pos, const ModelConfig *cfg) {
    int dim = cfg->dim;
    int n_heads = cfg->n_heads;
    int head_dim = cfg->head_dim;

    if (pos < 0) {
        fprintf(stderr, "ERROR: Position %d is negative\n", pos);
        memset(output, 0, dim * sizeof(float));
        return;
    }

    if (cache->cache_pos != pos) {
        fprintf(stderr, "ERROR: Cache position mismatch (cache=%d, expected=%d)\n",
                cache->cache_pos, pos);
        memset(output, 0, dim * sizeof(float));
        return;
    }

    kv_cache_advance_window(cache);

    int cache_size = kv_cache_size(cache);
    int window_start = cache->window_start;

    float *q = (float*)malloc(dim * sizeof(float));
    float *k = (float*)malloc(dim * sizeof(float));
    float *v = (float*)malloc(dim * sizeof(float));
    float *att = (float*)malloc(n_heads * (cache_size + 1) * sizeof(float));

    if (!q || !k || !v || !att) {
        fprintf(stderr, "ERROR: Memory allocation failed\n");
        free(q); free(k); free(v); free(att);
        memset(output, 0, dim * sizeof(float));
        return;
    }

    cblas_sgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0f, w->Wq, dim, input, 1, 0.0f, q, 1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0f, w->Wk, dim, input, 1, 0.0f, k, 1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0f, w->Wv, dim, input, 1, 0.0f, v, 1);

    apply_rope(q, k, pos, dim, head_dim, n_heads);

    int cache_slot = kv_cache_get_slot(cache, pos);
    memcpy(cache->k_cache + cache_slot * dim, k, dim * sizeof(float));
    memcpy(cache->v_cache + cache_slot * dim, v, dim * sizeof(float));
    cache->cache_pos = pos + 1;

    float *xb = (float*)calloc(dim, sizeof(float));
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int h = 0; h < n_heads; h++) {
        float *q_head = q + h * head_dim;

        int att_idx = 0;
        for (int abs_pos = window_start; abs_pos <= pos; abs_pos++) {
            int slot = kv_cache_get_slot(cache, abs_pos);
            float *k_head = cache->k_cache + slot * dim + h * head_dim;
            float score = 0.0f;
            for (int i = 0; i < head_dim; i++) {
                score += q_head[i] * k_head[i];
            }
            att[h * (cache_size + 1) + att_idx++] = score * scale;
        }

        int num_tokens = cache_size + 1;
        float max_score = att[h * num_tokens];
        for (int t = 1; t < num_tokens; t++) {
            if (att[h * num_tokens + t] > max_score) {
                max_score = att[h * num_tokens + t];
            }
        }

        float sum = 0.0f;
        for (int t = 0; t < num_tokens; t++) {
            att[h * num_tokens + t] = expf(att[h * num_tokens + t] - max_score);
            sum += att[h * num_tokens + t];
        }

        if (sum < 1e-10f) {
            float uniform = 1.0f / num_tokens;
            for (int t = 0; t < num_tokens; t++) {
                att[h * num_tokens + t] = uniform;
            }
        } else {
            for (int t = 0; t < num_tokens; t++) {
                att[h * num_tokens + t] /= sum;
            }
        }

        float *xb_head = xb + h * head_dim;
        att_idx = 0;
        for (int abs_pos = window_start; abs_pos <= pos; abs_pos++) {
            int slot = kv_cache_get_slot(cache, abs_pos);
            float *v_head = cache->v_cache + slot * dim + h * head_dim;
            float a = att[h * num_tokens + att_idx++];
            for (int i = 0; i < head_dim; i++) {
                xb_head[i] += a * v_head[i];
            }
        }
    }

    // Output projection
    cblas_sgemv(CblasRowMajor, CblasNoTrans, dim, dim, 1.0f, w->Wo, dim, xb, 1, 0.0f, output, 1);

    free(q);
    free(k);
    free(v);
    free(att);
    free(xb);
}

// Token sampling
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

// Batched attention with cache - processes all sequences in a batch
static void batched_attention_with_cache(float *outputs, const float *inputs,
                                        LayerWeights *w, BatchedKVCache *cache,
                                        const int *positions, int batch_size,
                                        const ModelConfig *cfg) {
    int dim = cfg->dim;

    // Process each sequence in the batch
    for (int b = 0; b < batch_size; b++) {
        int pos = positions[b];

        // Skip inactive sequences (pos < 0 means this sequence is done with prefill)
        if (pos < 0) {
            // Zero out output for inactive sequences
            memset(outputs + b * dim, 0, dim * sizeof(float));
            continue;
        }

        const float *input = inputs + b * dim;
        float *output = outputs + b * dim;

        // Create a single-sequence KVCache view for this batch element
        KVCache single_cache;
        single_cache.k_cache = cache->k_cache + b * cache->max_size * cache->dim;
        single_cache.v_cache = cache->v_cache + b * cache->max_size * cache->dim;
        single_cache.cache_pos = cache->cache_pos[b];
        single_cache.window_start = cache->window_start[b];
        single_cache.max_size = cache->max_size;

        // Process using single-sequence attention
        attention_with_cache(output, input, w, &single_cache, pos, cfg);

        // Update batched cache state
        cache->cache_pos[b] = single_cache.cache_pos;
        cache->window_start[b] = single_cache.window_start;
    }
}

// Batched forward pass for single token with KV cache
static void batched_forward_pass_cached(LayerKernels *kern, LayerWeights *lw,
                                       BatchedLayerActs *acts, float *logits_batch,
                                       const uint16_t *tokens, const int *positions,
                                       int batch_size, float *rms_final,
                                       float *embed, const ModelConfig *cfg) {
    int DIM = cfg->dim;
    int VOCAB = cfg->vocab_size;
    int n_layers = cfg->n_layers;

    // Allocate temporary buffers for batch processing
    float *x_batch = (float*)malloc(batch_size * DIM * sizeof(float));
    if (!x_batch) {
        fprintf(stderr, "ERROR: Failed to allocate batch buffer\n");
        return;
    }

    // Get embeddings for all tokens in batch
    for (int b = 0; b < batch_size; b++) {
        int token = tokens[b];
        for (int d = 0; d < DIM; d++) {
            x_batch[b * DIM + d] = embed[token * DIM + d];
        }
    }

    // Process through all layers
    for (int L = 0; L < n_layers; L++) {
        BatchedLayerActs *ac = &acts[L];

        // RMSNorm + Attention for all sequences
        float *x_norm = (float*)malloc(batch_size * DIM * sizeof(float));
        if (!x_norm) {
            fprintf(stderr, "ERROR: Failed to allocate norm buffer\n");
            free(x_batch);
            return;
        }

        for (int b = 0; b < batch_size; b++) {
            float *x = x_batch + b * DIM;
            float *norm = x_norm + b * DIM;

            // RMSNorm
            float sum_sq = 0.0f;
            for (int d = 0; d < DIM; d++) {
                sum_sq += x[d] * x[d];
            }
            float rms = sqrtf(sum_sq / DIM + 1e-5f);
            float scale = 1.0f / rms;
            for (int d = 0; d < DIM; d++) {
                norm[d] = x[d] * scale * lw[L].rms_att[d];
            }
        }

        // Batched attention
        float *att_out = (float*)malloc(batch_size * DIM * sizeof(float));
        if (!att_out) {
            fprintf(stderr, "ERROR: Failed to allocate attention output\n");
            free(x_norm);
            free(x_batch);
            return;
        }

        batched_attention_with_cache(att_out, x_norm, &lw[L], &ac->kv_cache,
                                     positions, batch_size, cfg);
        free(x_norm);

        // Residual connection
        for (int b = 0; b < batch_size; b++) {
            for (int d = 0; d < DIM; d++) {
                x_batch[b * DIM + d] += att_out[b * DIM + d];
            }
        }
        free(att_out);

        // RMSNorm + FFN for all sequences
        float *x2_norm = (float*)malloc(batch_size * DIM * sizeof(float));
        if (!x2_norm) {
            fprintf(stderr, "ERROR: Failed to allocate norm buffer\n");
            free(x_batch);
            return;
        }

        for (int b = 0; b < batch_size; b++) {
            float *x = x_batch + b * DIM;
            float *norm = x2_norm + b * DIM;

            // RMSNorm
            float sum_sq = 0.0f;
            for (int d = 0; d < DIM; d++) {
                sum_sq += x[d] * x[d];
            }
            float rms = sqrtf(sum_sq / DIM + 1e-5f);
            float scale = 1.0f / rms;
            for (int d = 0; d < DIM; d++) {
                norm[d] = x[d] * scale * lw[L].rms_ffn[d];
            }
        }

        // FFN for all sequences
        for (int b = 0; b < batch_size; b++) {
            float *norm = x2_norm + b * DIM;
            float *h1 = (float*)malloc(cfg->hidden_dim * sizeof(float));
            float *h3 = (float*)malloc(cfg->hidden_dim * sizeof(float));

            if (!h1 || !h3) {
                free(h1); free(h3);
                continue;
            }

            cblas_sgemv(CblasRowMajor, CblasNoTrans, cfg->hidden_dim, DIM,
                       1.0f, lw[L].W1, DIM, norm, 1, 0.0f, h1, 1);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, cfg->hidden_dim, DIM,
                       1.0f, lw[L].W3, DIM, norm, 1, 0.0f, h3, 1);

            // SwiGLU activation
            for (int i = 0; i < cfg->hidden_dim; i++) {
                float silu = h1[i] / (1.0f + expf(-h1[i]));
                h1[i] = silu * h3[i];
            }
            free(h3);

            // Output projection
            float *ffn_out = (float*)malloc(DIM * sizeof(float));
            if (ffn_out) {
                cblas_sgemv(CblasRowMajor, CblasNoTrans, DIM, cfg->hidden_dim,
                           1.0f, lw[L].W2, cfg->hidden_dim, h1, 1, 0.0f, ffn_out, 1);

                // Residual connection
                for (int d = 0; d < DIM; d++) {
                    x_batch[b * DIM + d] += ffn_out[d];
                }
                free(ffn_out);
            }
            free(h1);
        }
        free(x2_norm);
    }

    // Final RMSNorm and classifier for all sequences
    for (int b = 0; b < batch_size; b++) {
        float *x = x_batch + b * DIM;
        float *logits = logits_batch + b * VOCAB;
        float *x_final = (float*)malloc(DIM * sizeof(float));

        if (!x_final) continue;

        // Final RMSNorm
        float sum_sq = 0.0f;
        for (int d = 0; d < DIM; d++) {
            sum_sq += x[d] * x[d];
        }
        float rms = sqrtf(sum_sq / DIM + 1e-5f);
        float scale = 1.0f / rms;
        for (int d = 0; d < DIM; d++) {
            x_final[d] = x[d] * scale * rms_final[d];
        }

        // Classifier
        cblas_sgemv(CblasRowMajor, CblasNoTrans, VOCAB, DIM,
                   1.0f, embed, DIM, x_final, 1, 0.0f, logits, 1);
        free(x_final);
    }

    free(x_batch);
}
