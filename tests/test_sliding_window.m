#define ACCELERATE_NEW_LAPACK
#include "../include/model_config.h"
#include "../include/model_io.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define TEST_PASSED() printf("✓ %s\n", __func__)
#define ASSERT_EQ(a, b) do { \
    if ((a) != (b)) { \
        fprintf(stderr, "FAIL %s:%d: %d != %d\n", __func__, __LINE__, (int)(a), (int)(b)); \
        exit(1); \
    } \
} while(0)

void test_kv_cache_get_slot() {
    KVCache cache;
    cache.max_size = 8;
    cache.window_start = 0;
    cache.cache_pos = 0;

    ASSERT_EQ(kv_cache_get_slot(&cache, 0), 0);
    ASSERT_EQ(kv_cache_get_slot(&cache, 1), 1);
    ASSERT_EQ(kv_cache_get_slot(&cache, 7), 7);
    ASSERT_EQ(kv_cache_get_slot(&cache, 8), 0);
    ASSERT_EQ(kv_cache_get_slot(&cache, 9), 1);
    ASSERT_EQ(kv_cache_get_slot(&cache, 15), 7);
    ASSERT_EQ(kv_cache_get_slot(&cache, 16), 0);

    TEST_PASSED();
}

void test_kv_cache_size() {
    KVCache cache;
    cache.max_size = 8;
    cache.window_start = 0;

    cache.cache_pos = 0;
    ASSERT_EQ(kv_cache_size(&cache), 0);

    cache.cache_pos = 5;
    ASSERT_EQ(kv_cache_size(&cache), 5);

    cache.cache_pos = 8;
    ASSERT_EQ(kv_cache_size(&cache), 8);

    cache.cache_pos = 10;
    ASSERT_EQ(kv_cache_size(&cache), 8);

    cache.window_start = 5;
    cache.cache_pos = 10;
    ASSERT_EQ(kv_cache_size(&cache), 5);

    cache.window_start = 10;
    cache.cache_pos = 18;
    ASSERT_EQ(kv_cache_size(&cache), 8);

    TEST_PASSED();
}

void test_kv_cache_is_full() {
    KVCache cache;
    cache.max_size = 8;
    cache.window_start = 0;

    cache.cache_pos = 0;
    assert(!kv_cache_is_full(&cache));

    cache.cache_pos = 7;
    assert(!kv_cache_is_full(&cache));

    cache.cache_pos = 8;
    assert(kv_cache_is_full(&cache));

    cache.cache_pos = 10;
    assert(kv_cache_is_full(&cache));

    cache.window_start = 5;
    cache.cache_pos = 12;
    assert(!kv_cache_is_full(&cache));

    cache.cache_pos = 13;
    assert(kv_cache_is_full(&cache));

    TEST_PASSED();
}

void test_kv_cache_advance_window() {
    KVCache cache;
    cache.max_size = 8;
    cache.window_start = 0;
    cache.cache_pos = 0;

    for (int pos = 0; pos < 5; pos++) {
        kv_cache_advance_window(&cache);
        cache.cache_pos++;
    }
    ASSERT_EQ(cache.window_start, 0);

    for (int pos = 5; pos < 8; pos++) {
        kv_cache_advance_window(&cache);
        cache.cache_pos++;
    }
    ASSERT_EQ(cache.window_start, 0);

    kv_cache_advance_window(&cache);
    cache.cache_pos++;
    ASSERT_EQ(cache.window_start, 1);

    kv_cache_advance_window(&cache);
    cache.cache_pos++;
    ASSERT_EQ(cache.window_start, 2);

    for (int pos = 10; pos < 15; pos++) {
        kv_cache_advance_window(&cache);
        cache.cache_pos++;
    }
    ASSERT_EQ(cache.window_start, 7);

    TEST_PASSED();
}

void test_sliding_window_basic() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 4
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
        input[i] = 0.1f * (float)i / cfg.dim;
    }

    for (int pos = 0; pos < 10; pos++) {
        attention_with_cache(output, input, &w, &act.kv_cache, pos, &cfg);

        assert(act.kv_cache.cache_pos == pos + 1);

        if (pos < cfg.seq_len) {
            ASSERT_EQ(act.kv_cache.window_start, 0);
            ASSERT_EQ(kv_cache_size(&act.kv_cache), pos + 1);
        } else {
            ASSERT_EQ(act.kv_cache.window_start, pos - cfg.seq_len + 1);
            ASSERT_EQ(kv_cache_size(&act.kv_cache), cfg.seq_len);
        }
    }

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_sliding_window_cache_reuse() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 4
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

    float k_sum_initial[10];
    for (int pos = 0; pos < 10; pos++) {
        attention_with_cache(output, input, &w, &act.kv_cache, pos, &cfg);

        k_sum_initial[pos] = 0.0f;
        int slot = kv_cache_get_slot(&act.kv_cache, pos);
        for (int d = 0; d < cfg.dim; d++) {
            k_sum_initial[pos] += fabsf(act.kv_cache.k_cache[slot * cfg.dim + d]);
        }
    }

    for (int pos = 0; pos < 4; pos++) {
        int slot = kv_cache_get_slot(&act.kv_cache, pos);
        float k_sum = 0.0f;
        for (int d = 0; d < cfg.dim; d++) {
            k_sum += fabsf(act.kv_cache.k_cache[slot * cfg.dim + d]);
        }
        assert(fabsf(k_sum - k_sum_initial[pos]) > 1e-6);
    }

    for (int pos = 6; pos < 10; pos++) {
        int slot = kv_cache_get_slot(&act.kv_cache, pos);
        float k_sum = 0.0f;
        for (int d = 0; d < cfg.dim; d++) {
            k_sum += fabsf(act.kv_cache.k_cache[slot * cfg.dim + d]);
        }
        assert(fabsf(k_sum - k_sum_initial[pos]) < 1e-5);
    }

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_sliding_window_long_sequence() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 8
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    srand(42);
    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wk[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wv[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
        w.Wo[i] = 0.01f * (float)(rand() % 100 - 50) / 50.0f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output = (float*)calloc(cfg.dim, sizeof(float));

    for (int i = 0; i < cfg.dim; i++) {
        input[i] = 0.5f;
    }

    for (int pos = 0; pos < 100; pos++) {
        attention_with_cache(output, input, &w, &act.kv_cache, pos, &cfg);

        assert(act.kv_cache.cache_pos == pos + 1);

        if (pos < cfg.seq_len) {
            ASSERT_EQ(kv_cache_size(&act.kv_cache), pos + 1);
        } else {
            ASSERT_EQ(kv_cache_size(&act.kv_cache), cfg.seq_len);
        }

        int has_nan = 0, has_inf = 0;
        for (int i = 0; i < cfg.dim; i++) {
            if (isnan(output[i])) has_nan = 1;
            if (isinf(output[i])) has_inf = 1;
        }
        assert(has_nan == 0);
        assert(has_inf == 0);
    }

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

void test_clear_resets_window() {
    ModelConfig cfg = {
        .dim = 32,
        .hidden_dim = 64,
        .n_heads = 2,
        .head_dim = 16,
        .seq_len = 4
    };

    LayerWeights w = layer_weights_alloc(&cfg);
    LayerActs act = layer_acts_alloc(&cfg);

    srand(42);
    for (int i = 0; i < cfg.dim * cfg.dim; i++) {
        w.Wq[i] = w.Wk[i] = w.Wv[i] = w.Wo[i] = 0.01f;
    }

    float *input = (float*)calloc(cfg.dim, sizeof(float));
    float *output = (float*)calloc(cfg.dim, sizeof(float));

    for (int i = 0; i < cfg.dim; i++) {
        input[i] = 1.0f;
    }

    for (int pos = 0; pos < 10; pos++) {
        attention_with_cache(output, input, &w, &act.kv_cache, pos, &cfg);
    }

    ASSERT_EQ(act.kv_cache.cache_pos, 10);
    ASSERT_EQ(act.kv_cache.window_start, 6);

    kv_cache_clear(&act.kv_cache);

    ASSERT_EQ(act.kv_cache.cache_pos, 0);
    ASSERT_EQ(act.kv_cache.window_start, 0);
    ASSERT_EQ(kv_cache_size(&act.kv_cache), 0);

    free(input);
    free(output);
    layer_weights_free(&w);
    layer_acts_free(&act);
    TEST_PASSED();
}

int main() {
    printf("Running Sliding Window Tests\n");
    printf("=============================\n\n");

    test_kv_cache_get_slot();
    test_kv_cache_size();
    test_kv_cache_is_full();
    test_kv_cache_advance_window();
    test_sliding_window_basic();
    test_sliding_window_cache_reuse();
    test_sliding_window_long_sequence();
    test_clear_resets_window();

    printf("\n=============================\n");
    printf("All sliding window tests passed! ✓\n");
    return 0;
}
