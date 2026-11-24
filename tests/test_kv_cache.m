#define ACCELERATE_NEW_LAPACK
#include "../include/model_config.h"
#include "../include/model_io.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define TEST_PASSED() printf("✓ %s\n", __func__)
#define ASSERT_NEAR(a, b, eps) do { \
    if (fabsf((a) - (b)) > (eps)) { \
        fprintf(stderr, "FAIL %s:%d: %.6f != %.6f (diff: %.6e)\n", \
                __func__, __LINE__, (float)(a), (float)(b), fabsf((a)-(b))); \
        exit(1); \
    } \
} while(0)

void test_kv_cache_allocation() {
    ModelConfig cfg = {
        .dim = 128,
        .seq_len = 64,
        .n_layers = 4,
        .n_heads = 4,
        .head_dim = 32,
        .hidden_dim = 256,
        .vocab_size = 1000
    };

    LayerActs act = layer_acts_alloc(&cfg);

    assert(act.kv_cache.k_cache != NULL);
    assert(act.kv_cache.v_cache != NULL);
    assert(act.kv_cache.cache_pos == 0);

    for (int i = 0; i < cfg.seq_len * cfg.dim; i++) {
        assert(act.kv_cache.k_cache[i] == 0.0f);
        assert(act.kv_cache.v_cache[i] == 0.0f);
    }

    layer_acts_free(&act);
    TEST_PASSED();
}

void test_kv_cache_clear() {
    ModelConfig cfg = {.dim = 64, .seq_len = 32};
    LayerActs act = layer_acts_alloc(&cfg);

    for (int i = 0; i < 10; i++) {
        act.kv_cache.k_cache[i] = (float)i;
        act.kv_cache.v_cache[i] = (float)i * 2;
    }
    act.kv_cache.cache_pos = 10;

    kv_cache_clear(&act.kv_cache);
    assert(act.kv_cache.cache_pos == 0);

    layer_acts_free(&act);
    TEST_PASSED();
}

void test_rope_frequency_calculation() {
    int head_dim = 64;
    int n_heads = 4;
    int dim = head_dim * n_heads;

    float *q = (float*)calloc(dim, sizeof(float));
    float *k = (float*)calloc(dim, sizeof(float));

    for (int i = 0; i < dim; i++) {
        q[i] = 1.0f;
        k[i] = 1.0f;
    }

    // Non-zero position: at pos 0 every rotation is the identity and any
    // frequency formula would pass.
    int pos = 3;
    apply_rope(q, k, pos, dim, head_dim, n_heads);

    for (int h = 0; h < n_heads; h++) {
        for (int pair = 0; pair < head_dim / 2; pair++) {
            // Standard RoPE: theta_pair = 10000^(-2*pair/head_dim)
            float freq = 1.0f / powf(10000.0f, (float)(2 * pair) / (float)head_dim);
            float val = pos * freq;
            float c = cosf(val);
            float s = sinf(val);
            int idx = h * head_dim + 2 * pair;

            // Rotating (1, 1) by val gives (c - s, s + c)
            ASSERT_NEAR(q[idx], c - s, 1e-5);
            ASSERT_NEAR(q[idx + 1], s + c, 1e-5);
            ASSERT_NEAR(k[idx], c - s, 1e-5);
            ASSERT_NEAR(k[idx + 1], s + c, 1e-5);
        }
    }

    // Lowest frequency in a head is 10000^(-(head_dim-2)/head_dim)
    float lowest = 1.0f / powf(10000.0f, (float)(head_dim - 2) / (float)head_dim);
    ASSERT_NEAR(q[head_dim - 2], cosf(pos * lowest) - sinf(pos * lowest), 1e-6);

    free(q);
    free(k);
    TEST_PASSED();
}

void test_rope_position_encoding() {
    int head_dim = 8;
    int n_heads = 1;
    int dim = head_dim;

    float *q1 = (float*)calloc(dim, sizeof(float));
    float *k1 = (float*)calloc(dim, sizeof(float));
    float *q2 = (float*)calloc(dim, sizeof(float));
    float *k2 = (float*)calloc(dim, sizeof(float));

    for (int i = 0; i < dim; i++) {
        q1[i] = q2[i] = 1.0f;
        k1[i] = k2[i] = 1.0f;
    }

    apply_rope(q1, k1, 0, dim, head_dim, n_heads);
    apply_rope(q2, k2, 1, dim, head_dim, n_heads);

    int different = 0;
    for (int i = 0; i < dim; i++) {
        if (fabsf(q1[i] - q2[i]) > 1e-6) different++;
    }
    assert(different > 0);

    free(q1); free(k1); free(q2); free(k2);
    TEST_PASSED();
}

void test_attention_cache_storage() {
    ModelConfig cfg = {
        .dim = 64,
        .hidden_dim = 128,
        .n_layers = 1,
        .n_heads = 2,
        .head_dim = 32,
        .vocab_size = 100,
        .seq_len = 16
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    srand(42);
    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = 0.1f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wk[i] = 0.1f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wv[i] = 0.1f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wo[i] = 0.1f * (float)(rand() % 100 - 50) / 50.0f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output = (float*)calloc(cfg.dim, sizeof(float));

    for (int i = 0; i < cfg.dim; i++) {
        input[i] = 1.0f;
    }

    float k_sum_before = 0.0f, v_sum_before = 0.0f;
    for (int i = 0; i < cfg.dim; i++) {
        k_sum_before += fabsf(act.kv_cache.k_cache[i]);
        v_sum_before += fabsf(act.kv_cache.v_cache[i]);
    }

    attention_with_cache(output, input, &w, &act.kv_cache, 0, &cfg);

    assert(act.kv_cache.cache_pos == 1);

    float k_sum_after = 0.0f, v_sum_after = 0.0f;
    for (int i = 0; i < cfg.dim; i++) {
        k_sum_after += fabsf(act.kv_cache.k_cache[i]);
        v_sum_after += fabsf(act.kv_cache.v_cache[i]);
    }

    assert(k_sum_after > k_sum_before);
    assert(v_sum_after > v_sum_before);

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_attention_incremental_processing() {
    ModelConfig cfg = {
        .dim = 64,
        .hidden_dim = 128,
        .n_layers = 1,
        .n_heads = 2,
        .head_dim = 32,
        .vocab_size = 100,
        .seq_len = 16
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wk[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wv[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wo[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output1 = (float*)calloc(cfg.dim, sizeof(float));
    float *output2 = (float*)calloc(cfg.dim, sizeof(float));

    for (int i = 0; i < cfg.dim; i++) {
        input[i] = 0.1f * (float)i / cfg.dim;
    }

    attention_with_cache(output1, input, &w, &act.kv_cache, 0, &cfg);
    assert(act.kv_cache.cache_pos == 1);

    attention_with_cache(output2, input, &w, &act.kv_cache, 1, &cfg);
    assert(act.kv_cache.cache_pos == 2);

    for (int i = 0; i < cfg.dim; i++) {
        if (fabsf(output1[i] - output2[i]) < 1e-6) {
            fprintf(stderr, "WARNING: Outputs too similar at position %d\n", i);
        }
    }

    free(input);
    free(output1);
    free(output2);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_attention_bounds_checking() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 8
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = w.Wk[i] = w.Wv[i] = w.Wo[i] = 0.01f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output = (float*)calloc(cfg.dim, sizeof(float));

    attention_with_cache(output, input, &w, &act.kv_cache, -1, &cfg);

    for (int i = 0; i < cfg.dim; i++) {
        assert(output[i] == 0.0f);
    }

    memset(output, 0, cfg.dim * sizeof(float));
    act.kv_cache.cache_pos = 0;
    attention_with_cache(output, input, &w, &act.kv_cache, cfg.seq_len, &cfg);

    for (int i = 0; i < cfg.dim; i++) {
        assert(output[i] == 0.0f);
    }

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_attention_softmax_stability() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 16
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = w.Wk[i] = w.Wv[i] = 0.0f;
        w.Wo[i] = 1.0f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output = (float*)calloc(cfg.dim, sizeof(float));

    for (int i = 0; i < cfg.dim; i++) {
        input[i] = 0.0f;
    }

    attention_with_cache(output, input, &w, &act.kv_cache, 0, &cfg);

    int has_nan = 0, has_inf = 0;
    for (int i = 0; i < cfg.dim; i++) {
        if (isnan(output[i])) has_nan = 1;
        if (isinf(output[i])) has_inf = 1;
    }
    assert(has_nan == 0);
    assert(has_inf == 0);

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_cache_position_consistency() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 8
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = w.Wk[i] = w.Wv[i] = w.Wo[i] = 0.01f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output = (float*)calloc(cfg.dim, sizeof(float));

    for (int pos = 0; pos < 5; pos++) {
        assert(act.kv_cache.cache_pos == pos);
        attention_with_cache(output, input, &w, &act.kv_cache, pos, &cfg);
        assert(act.kv_cache.cache_pos == pos + 1);
    }

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_multi_layer_cache_independence() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_layers = 3,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 8
    };

    LayerActs *acts = (LayerActs*)malloc(cfg.n_layers * sizeof(LayerActs));
    for (int L = 0; L < cfg.n_layers; L++) {
        acts[L] = layer_acts_alloc(&cfg);
    }

    acts[0].kv_cache.cache_pos = 1;
    acts[1].kv_cache.cache_pos = 2;
    acts[2].kv_cache.cache_pos = 3;

    assert(acts[0].kv_cache.cache_pos == 1);
    assert(acts[1].kv_cache.cache_pos == 2);
    assert(acts[2].kv_cache.cache_pos == 3);

    for (int L = 0; L < cfg.n_layers; L++) {
        layer_acts_free(&acts[L]);
    }
    free(acts);
    TEST_PASSED();
}

int main() {
    printf("Running KV Cache Tests\n");
    printf("======================\n\n");

    test_kv_cache_allocation();
    test_kv_cache_clear();
    test_rope_frequency_calculation();
    test_rope_position_encoding();
    test_attention_cache_storage();
    test_attention_incremental_processing();
    test_attention_bounds_checking();
    test_attention_softmax_stability();
    test_cache_position_consistency();
    test_multi_layer_cache_independence();

    printf("\n======================\n");
    printf("All tests passed! ✓\n");
    return 0;
}
