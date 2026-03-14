// model_config.h — Dynamic model configuration
#pragma once
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#import <mach/mach_time.h>
#import <Accelerate/Accelerate.h>
#include <math.h>
#include <unistd.h>
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/sysctl.h>

// llama2.c model file header
typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
} Llama2Header;

// Runtime model configuration
typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;  // For GQA (grouped query attention), not implemented yet
    int vocab_size;
    int seq_len;
    int head_dim;
    bool shared_classifier;  // Whether embed and classifier weights are shared
} ModelConfig;

// Per-layer weights
typedef struct {
    float *Wq, *Wk, *Wv, *Wo;
    float *W1, *W2, *W3;
    float *rms_att, *rms_ffn;
} LayerWeights;

// KV cache for one layer
typedef struct {
    float *k_cache;     // [seq_len, dim] cached keys
    float *v_cache;     // [seq_len, dim] cached values
    int cache_pos;      // current cache position (number of cached tokens)
    int window_start;   // absolute position of first cached token (for sliding window)
    int max_size;       // maximum cache size (seq_len)
} KVCache;

// Batched KV cache for one layer (supports multiple sequences)
typedef struct {
    float *k_cache;     // [batch_size, seq_len, dim] cached keys
    float *v_cache;     // [batch_size, seq_len, dim] cached values
    int *cache_pos;     // [batch_size] current cache position per sequence
    int *window_start;  // [batch_size] window start per sequence
    int batch_size;     // number of sequences in batch
    int max_size;       // maximum cache size (seq_len)
    int dim;            // feature dimension
} BatchedKVCache;

// Sequence state for batch processing
typedef struct {
    uint16_t *tokens;   // [max_len] token buffer for this sequence
    int n_tokens;       // current number of tokens
    bool done;          // whether sequence has finished (EOS)
    int max_tokens;     // maximum token capacity
} SequenceState;

// Batch manager
typedef struct {
    SequenceState *sequences;  // [batch_size] per-sequence state
    int batch_size;            // number of sequences
    int active_count;          // number of non-finished sequences
} BatchManager;

// Per-layer activation buffers
typedef struct {
    float *o_out;       // [dim, seq] Wo output
    float *x2;          // [dim, seq] residual after attn
    float *ffn_out;     // [dim, seq] FFN output
    KVCache kv_cache;   // KV cache for this layer (single sequence)
} LayerActs;

// Per-layer activation buffers for batched inference
typedef struct {
    float *o_out;         // [batch_size, dim, seq] Wo output
    float *x2;            // [batch_size, dim, seq] residual after attn
    float *ffn_out;       // [batch_size, dim, seq] FFN output
    BatchedKVCache kv_cache;  // Batched KV cache for this layer
} BatchedLayerActs;

// ANE kernel wrapper
typedef struct {
    void *model;
    IOSurfaceRef ioIn, ioOut;
    void *request;
    void *tmpDir;
} Kern;

// ANE kernels per layer (inference only)
typedef struct {
    Kern *fwdAttn;
    Kern *fwdFFN;
} LayerKernels;

// Globals (declared here, defined in ane_compiler.h)
extern Class g_D, g_I, g_AR, g_AIO;
extern mach_timebase_info_data_t g_tb;
extern int g_compile_count;

// Forward declarations
void ane_init(void);
double tb_ms(uint64_t t);

// Load model config from file header
static bool load_model_config(ModelConfig *cfg, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;

    Llama2Header hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) {
        fclose(f);
        return false;
    }
    fclose(f);

    cfg->dim = hdr.dim;
    cfg->hidden_dim = hdr.hidden_dim;
    cfg->n_layers = hdr.n_layers;
    cfg->n_heads = hdr.n_heads;
    cfg->n_kv_heads = hdr.n_kv_heads;
    cfg->vocab_size = abs(hdr.vocab_size);
    cfg->seq_len = hdr.seq_len;
    cfg->head_dim = cfg->dim / cfg->n_heads;
    cfg->shared_classifier = (hdr.vocab_size > 0);

    return true;
}

// Dynamic allocation helpers
static LayerWeights layer_weights_alloc(const ModelConfig *cfg) {
    LayerWeights w;
    size_t dim2 = cfg->dim * cfg->dim;
    size_t hd = cfg->hidden_dim * cfg->dim;
    size_t dh = cfg->dim * cfg->hidden_dim;

    w.Wq = (float*)malloc(dim2 * 4);
    w.Wk = (float*)malloc(dim2 * 4);
    w.Wv = (float*)malloc(dim2 * 4);
    w.Wo = (float*)malloc(dim2 * 4);
    w.W1 = (float*)malloc(hd * 4);
    w.W2 = (float*)malloc(dh * 4);
    w.W3 = (float*)malloc(hd * 4);
    w.rms_att = (float*)malloc(cfg->dim * 4);
    w.rms_ffn = (float*)malloc(cfg->dim * 4);

    return w;
}

static void layer_weights_free(LayerWeights *w) {
    free(w->Wq); free(w->Wk); free(w->Wv); free(w->Wo);
    free(w->W1); free(w->W2); free(w->W3);
    free(w->rms_att); free(w->rms_ffn);
}

static LayerActs layer_acts_alloc(const ModelConfig *cfg) {
    LayerActs a;
    size_t sd = cfg->seq_len * cfg->dim;

    a.o_out = (float*)malloc(sd * 4);
    a.x2 = (float*)malloc(sd * 4);
    a.ffn_out = (float*)malloc(sd * 4);

    // Allocate KV cache [seq_len, dim] for each
    a.kv_cache.k_cache = (float*)calloc(sd, 4);
    a.kv_cache.v_cache = (float*)calloc(sd, 4);
    a.kv_cache.cache_pos = 0;
    a.kv_cache.window_start = 0;
    a.kv_cache.max_size = cfg->seq_len;

    return a;
}

static void layer_acts_free(LayerActs *a) {
    free(a->o_out);
    free(a->x2);
    free(a->ffn_out);
    free(a->kv_cache.k_cache);
    free(a->kv_cache.v_cache);
}

// Batched allocation functions
static BatchedLayerActs batched_layer_acts_alloc(const ModelConfig *cfg, int batch_size) {
    BatchedLayerActs a;
    size_t sd = cfg->seq_len * cfg->dim;
    size_t bsd = batch_size * sd;

    a.o_out = (float*)malloc(bsd * 4);
    a.x2 = (float*)malloc(bsd * 4);
    a.ffn_out = (float*)malloc(bsd * 4);

    // Allocate batched KV cache [batch_size, seq_len, dim]
    a.kv_cache.k_cache = (float*)calloc(bsd, 4);
    a.kv_cache.v_cache = (float*)calloc(bsd, 4);
    a.kv_cache.cache_pos = (int*)calloc(batch_size, sizeof(int));
    a.kv_cache.window_start = (int*)calloc(batch_size, sizeof(int));
    a.kv_cache.batch_size = batch_size;
    a.kv_cache.max_size = cfg->seq_len;
    a.kv_cache.dim = cfg->dim;

    return a;
}

static void batched_layer_acts_free(BatchedLayerActs *a) {
    free(a->o_out);
    free(a->x2);
    free(a->ffn_out);
    free(a->kv_cache.k_cache);
    free(a->kv_cache.v_cache);
    free(a->kv_cache.cache_pos);
    free(a->kv_cache.window_start);
}

// Batch manager functions
static BatchManager batch_manager_alloc(int batch_size, int max_tokens_per_seq) {
    BatchManager bm;
    bm.batch_size = batch_size;
    bm.active_count = batch_size;
    bm.sequences = (SequenceState*)malloc(batch_size * sizeof(SequenceState));

    for (int i = 0; i < batch_size; i++) {
        bm.sequences[i].tokens = (uint16_t*)calloc(max_tokens_per_seq, sizeof(uint16_t));
        bm.sequences[i].n_tokens = 0;
        bm.sequences[i].done = false;
        bm.sequences[i].max_tokens = max_tokens_per_seq;
    }

    return bm;
}

static void batch_manager_free(BatchManager *bm) {
    if (bm->sequences) {
        for (int i = 0; i < bm->batch_size; i++) {
            free(bm->sequences[i].tokens);
        }
        free(bm->sequences);
        bm->sequences = NULL;
    }
}

// Clear batched KV cache for all sequences in a layer
static void batched_kv_cache_clear(BatchedKVCache *cache) {
    for (int b = 0; b < cache->batch_size; b++) {
        cache->cache_pos[b] = 0;
        cache->window_start[b] = 0;
    }
}

// Get cache slot for absolute position in batched cache
static inline int batched_kv_cache_get_slot(const BatchedKVCache *cache, int abs_pos) {
    return abs_pos % cache->max_size;
}

// Get cache size for a specific sequence in batch
static inline int batched_kv_cache_size(const BatchedKVCache *cache, int batch_idx) {
    int size = cache->cache_pos[batch_idx] - cache->window_start[batch_idx];
    return (size < cache->max_size) ? size : cache->max_size;
}

// Check if cache is full for a specific sequence
static inline bool batched_kv_cache_is_full(const BatchedKVCache *cache, int batch_idx) {
    return (cache->cache_pos[batch_idx] - cache->window_start[batch_idx]) >= cache->max_size;
}

// Advance window for a specific sequence when cache is full
static inline void batched_kv_cache_advance_window(BatchedKVCache *cache, int batch_idx) {
    if (batched_kv_cache_is_full(cache, batch_idx)) {
        cache->window_start[batch_idx]++;
    }
}

// Clear all batched KV caches for all layers
static void clear_all_batched_kv_caches(BatchedLayerActs *acts, int n_layers) {
    for (int i = 0; i < n_layers; i++) {
        batched_kv_cache_clear(&acts[i].kv_cache);
    }
}

// Clear KV cache for a layer
static void kv_cache_clear(KVCache *cache) {
    cache->cache_pos = 0;
    cache->window_start = 0;
}

// Get cache slot for absolute position (circular buffer)
static inline int kv_cache_get_slot(const KVCache *cache, int abs_pos) {
    return abs_pos % cache->max_size;
}

// Get the number of valid tokens in cache
static inline int kv_cache_size(const KVCache *cache) {
    int size = cache->cache_pos - cache->window_start;
    return (size < cache->max_size) ? size : cache->max_size;
}

// Check if cache needs to slide window (is full)
static inline bool kv_cache_is_full(const KVCache *cache) {
    return (cache->cache_pos - cache->window_start) >= cache->max_size;
}

// Advance window when cache is full (for next token insertion)
static inline void kv_cache_advance_window(KVCache *cache) {
    if (kv_cache_is_full(cache)) {
        cache->window_start++;
    }
}

// Clear all KV caches
static void clear_all_kv_caches(LayerActs *acts, int n_layers) {
    for (int i = 0; i < n_layers; i++) {
        kv_cache_clear(&acts[i].kv_cache);
    }
}

// Print model info
static void print_model_info(const ModelConfig *cfg) {
    printf("=== Model Configuration ===\n");
    printf("Architecture: Llama 2\n");
    printf("Dimensions:   %d\n", cfg->dim);
    printf("Hidden:       %d\n", cfg->hidden_dim);
    printf("Layers:       %d\n", cfg->n_layers);
    printf("Heads:        %d\n", cfg->n_heads);
    printf("Head dim:     %d\n", cfg->head_dim);
    printf("Vocab size:   %d\n", cfg->vocab_size);
    printf("Max seq len:  %d\n", cfg->seq_len);

    // Calculate total parameters
    size_t layer_params = 4 * cfg->dim * cfg->dim +  // Wq, Wk, Wv, Wo
                         cfg->hidden_dim * cfg->dim +  // W1
                         cfg->dim * cfg->hidden_dim +  // W2
                         cfg->hidden_dim * cfg->dim +  // W3
                         2 * cfg->dim;                 // RMSNorm weights
    size_t total_params = cfg->n_layers * layer_params +
                         cfg->dim +                    // final RMSNorm
                         cfg->vocab_size * cfg->dim;   // embedding

    printf("Parameters:   %.2fM (%.2fB)\n", total_params/1e6, total_params/1e9);
    printf("Classifier:   %s\n", cfg->shared_classifier ? "shared with embedding" : "separate");

    // Memory estimates
    double weight_mem_fp32 = total_params * 4 / (1024.0*1024.0*1024.0);
    double weight_mem_fp16 = total_params * 2 / (1024.0*1024.0*1024.0);
    double act_mem = cfg->n_layers * cfg->seq_len * (cfg->dim * 3 + cfg->hidden_dim) * 4 / (1024.0*1024.0);

    printf("\nMemory estimates:\n");
    printf("  Weights (FP32):  %.2f GB\n", weight_mem_fp32);
    printf("  Weights (FP16):  %.2f GB\n", weight_mem_fp16);
    printf("  Activations:     %.0f MB\n", act_mem);
    printf("  Total (approx):  %.2f GB\n", weight_mem_fp16 + act_mem/1024.0);
    printf("\n");
}

// Check if model fits in available memory
static bool check_memory_requirements(const ModelConfig *cfg) {
    // Get system memory
    int64_t total_mem = 0;
    size_t len = sizeof(total_mem);
    sysctlbyname("hw.memsize", &total_mem, &len, NULL, 0);
    double total_gb = total_mem / (1024.0*1024.0*1024.0);

    // Calculate required memory
    size_t layer_params = 4 * cfg->dim * cfg->dim +
                         cfg->hidden_dim * cfg->dim +
                         cfg->dim * cfg->hidden_dim +
                         cfg->hidden_dim * cfg->dim +
                         2 * cfg->dim;
    size_t total_params = cfg->n_layers * layer_params + cfg->dim + cfg->vocab_size * cfg->dim;
    double required_gb = (total_params * 2) / (1024.0*1024.0*1024.0);  // FP16
    required_gb += (cfg->n_layers * cfg->seq_len * (cfg->dim * 3 + cfg->hidden_dim) * 4) / (1024.0*1024.0*1024.0);

    printf("System memory: %.0f GB\n", total_gb);
    printf("Required:      %.2f GB\n", required_gb);

    if (required_gb > total_gb * 0.8) {  // Leave 20% headroom
        printf("WARNING: Model may not fit in memory!\n\n");
        return false;
    }

    printf("Memory check: OK\n\n");
    return true;
}
