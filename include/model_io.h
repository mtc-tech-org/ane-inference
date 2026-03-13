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
