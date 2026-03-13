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
            // Fixed: Use (2*i)/head_dim for correct frequency calculation
            float freq = 1.0f / powf(10000.0f, (float)(2 * i) / (float)head_dim);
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
