// tokenizer.h - BPE tokenizer for Llama models
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdbool.h>

// Token ID constants
#define BOS_TOKEN_ID 1
#define EOS_TOKEN_ID 2
#define BYTE_PIECES_SIZE (256 * 2)  // 256 bytes, each 2 chars (value + null)
#define MAX_VOCAB_SIZE 1000000
#define MAX_PROMPT_LENGTH 8192  // Maximum characters in prompt

typedef struct {
    const char *str;  // Fixed: Made const for const-correctness
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    float *vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[BYTE_PIECES_SIZE];
} Tokenizer;

// All functions are static inline to avoid multiple definition errors
static inline int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

/**
 * Build tokenizer from file.
 *
 * @param t Tokenizer structure to initialize
 * @param tokenizer_path Path to tokenizer.bin file
 * @param vocab_size Expected vocabulary size
 * @return true on success, false on failure
 */
static inline bool build_tokenizer(Tokenizer *t, const char *tokenizer_path, int vocab_size) {
    // Input validation
    if (vocab_size <= 0 || vocab_size > MAX_VOCAB_SIZE) {
        fprintf(stderr, "ERROR: Invalid vocab_size: %d (must be 1-%d)\n", vocab_size, MAX_VOCAB_SIZE);
        return false;
    }

    // Initialize to NULL for safe cleanup
    t->vocab = NULL;
    t->vocab_scores = NULL;
    t->sorted_vocab = NULL;
    t->vocab_size = vocab_size;

    // Initialize byte pieces
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }

    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) {
        fprintf(stderr, "ERROR: Could not open tokenizer file: %s\n", tokenizer_path);
        return false;
    }

    // Allocate main arrays with NULL checks
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    if (!t->vocab) {
        fprintf(stderr, "ERROR: Out of memory allocating vocab array\n");
        fclose(file);
        return false;
    }

    // Initialize vocab pointers to NULL for safe cleanup
    for (int i = 0; i < vocab_size; i++) {
        t->vocab[i] = NULL;
    }

    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    if (!t->vocab_scores) {
        fprintf(stderr, "ERROR: Out of memory allocating vocab_scores\n");
        fclose(file);
        free(t->vocab);
        t->vocab = NULL;
        return false;
    }

    // Read max token length
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "ERROR: Failed to read max token length\n");
        fclose(file);
        free(t->vocab_scores);
        free(t->vocab);
        t->vocab = NULL;
        t->vocab_scores = NULL;
        return false;
    }

    // Read vocabulary
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) {
            fprintf(stderr, "ERROR: Failed to read vocab score %d\n", i);
            fclose(file);
            for (int j = 0; j < i; j++) free(t->vocab[j]);
            free(t->vocab);
            free(t->vocab_scores);
            t->vocab = NULL;
            t->vocab_scores = NULL;
            return false;
        }

        if (fread(&len, sizeof(int), 1, file) != 1) {
            fprintf(stderr, "ERROR: Failed to read vocab length %d\n", i);
            fclose(file);
            for (int j = 0; j < i; j++) free(t->vocab[j]);
            free(t->vocab);
            free(t->vocab_scores);
            t->vocab = NULL;
            t->vocab_scores = NULL;
            return false;
        }

        // Validate length
        if (len < 0 || len > 1024) {
            fprintf(stderr, "ERROR: Invalid vocab string length %d at index %d\n", len, i);
            fclose(file);
            for (int j = 0; j < i; j++) free(t->vocab[j]);
            free(t->vocab);
            free(t->vocab_scores);
            t->vocab = NULL;
            t->vocab_scores = NULL;
            return false;
        }

        t->vocab[i] = (char*)malloc(len + 1);
        if (!t->vocab[i]) {
            fprintf(stderr, "ERROR: Out of memory allocating vocab string %d\n", i);
            fclose(file);
            for (int j = 0; j < i; j++) free(t->vocab[j]);
            free(t->vocab);
            free(t->vocab_scores);
            t->vocab = NULL;
            t->vocab_scores = NULL;
            return false;
        }

        if (fread(t->vocab[i], len, 1, file) != 1) {
            fprintf(stderr, "ERROR: Failed to read vocab string %d\n", i);
            fclose(file);
            for (int j = 0; j <= i; j++) free(t->vocab[j]);
            free(t->vocab);
            free(t->vocab_scores);
            t->vocab = NULL;
            t->vocab_scores = NULL;
            return false;
        }
        t->vocab[i][len] = '\0';
    }
    fclose(file);

    // Build sorted vocab for binary search
    t->sorted_vocab = (TokenIndex*)malloc(vocab_size * sizeof(TokenIndex));
    if (!t->sorted_vocab) {
        fprintf(stderr, "ERROR: Out of memory allocating sorted_vocab\n");
        for (int i = 0; i < vocab_size; i++) free(t->vocab[i]);
        free(t->vocab);
        free(t->vocab_scores);
        t->vocab = NULL;
        t->vocab_scores = NULL;
        return false;
    }

    for (int i = 0; i < vocab_size; i++) {
        t->sorted_vocab[i].str = t->vocab[i];
        t->sorted_vocab[i].id = i;
    }
    qsort(t->sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);

    return true;
}

/**
 * Free tokenizer resources.
 */
static inline void free_tokenizer(Tokenizer *t) {
    if (t->vocab) {
        for (int i = 0; i < t->vocab_size; i++) {
            free(t->vocab[i]);
        }
        free(t->vocab);
        t->vocab = NULL;
    }
    free(t->vocab_scores);
    t->vocab_scores = NULL;
    free(t->sorted_vocab);
    t->sorted_vocab = NULL;
}

/**
 * Decode a token ID to text.
 *
 * @param t Tokenizer
 * @param prev_token Previous token ID (for spacing logic)
 * @param token Token ID to decode
 * @return Decoded text piece (pointer to internal buffer, do not free)
 */
static inline const char *decode(Tokenizer *t, int prev_token, int token) {
    // Bounds checking
    if (token < 0 || token >= t->vocab_size) {
        fprintf(stderr, "ERROR: Invalid token ID %d (vocab_size=%d)\n", token, t->vocab_size);
        return "";
    }

    const char *piece = t->vocab[token];

    // Skip leading space after BOS token
    if (prev_token == BOS_TOKEN_ID && piece[0] == ' ') {
        piece++;
    }

    // Handle byte fallback tokens like <0x0A>
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (const char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

/**
 * Safely print text piece, filtering non-printable single bytes.
 */
static inline void safe_printf(const char *piece) {
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;
        }
    }
    printf("%s", piece);
}

/**
 * Binary search for token string in sorted vocabulary.
 */
static inline int str_lookup(const char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // Create temporary TokenIndex with const string (no cast needed now)
    TokenIndex tok = { .str = str, .id = -1 };
    TokenIndex *res = (TokenIndex*)bsearch(&tok, sorted_vocab, vocab_size,
                                            sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

/**
 * Encode text to tokens using BPE algorithm.
 *
 * @param t Initialized tokenizer
 * @param text UTF-8 encoded input text (must not be NULL)
 * @param bos If true, prepend BOS token
 * @param eos If true, append EOS token
 * @param tokens Output buffer for token IDs
 * @param max_tokens Maximum capacity of tokens buffer
 * @param n_tokens Output: number of tokens encoded
 * @return true on success, false if buffer full or error
 */
static inline bool encode(Tokenizer *t, const char *text, int8_t bos, int8_t eos,
                          int *tokens, int max_tokens, int *n_tokens) {
    if (text == NULL) {
        fprintf(stderr, "ERROR: Cannot encode NULL text\n");
        return false;
    }

    if (t->sorted_vocab == NULL) {
        fprintf(stderr, "ERROR: Tokenizer not built\n");
        return false;
    }

    if (max_tokens <= 0) {
        fprintf(stderr, "ERROR: Invalid max_tokens: %d\n", max_tokens);
        return false;
    }

    // Allocate buffer for string operations with NULL check
    size_t buffer_size = t->max_token_length * 2 + 1 + 2;
    char *str_buffer = (char*)malloc(buffer_size * sizeof(char));
    if (!str_buffer) {
        fprintf(stderr, "ERROR: Out of memory allocating string buffer\n");
        return false;
    }

    size_t str_len = 0;
    *n_tokens = 0;

    // Add BOS token if requested
    if (bos) {
        if (*n_tokens >= max_tokens) {
            fprintf(stderr, "ERROR: Token buffer full (BOS)\n");
            free(str_buffer);
            return false;
        }
        tokens[(*n_tokens)++] = BOS_TOKEN_ID;
    }

    // Add dummy prefix space for non-empty text
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        if (dummy_prefix != -1) {
            if (*n_tokens >= max_tokens) {
                fprintf(stderr, "ERROR: Token buffer full (prefix)\n");
                free(str_buffer);
                return false;
            }
            tokens[(*n_tokens)++] = dummy_prefix;
        }
    }

    // Encode UTF-8 characters to tokens
    for (const char *c = text; *c != '\0'; c++) {
        // Check for UTF-8 continuation byte
        if ((*c & 0xC0) != 0x80) {
            str_len = 0;
        }
        str_buffer[str_len++] = *c;
        str_buffer[str_len] = '\0';

        // Continue accumulating UTF-8 multibyte character
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // Try to find the character in vocabulary
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            if (*n_tokens >= max_tokens) {
                fprintf(stderr, "ERROR: Token buffer full (encoding)\n");
                free(str_buffer);
                return false;
            }
            tokens[(*n_tokens)++] = id;
        } else {
            // Fallback to byte encoding
            const char *start = c - str_len + 1;
            for (size_t i = 0; i < str_len; i++) {
                // Fixed: Use snprintf instead of sprintf for safety
                snprintf(str_buffer, buffer_size, "<0x%02X>", (unsigned char)start[i]);
                id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
                if (id != -1) {
                    if (*n_tokens >= max_tokens) {
                        fprintf(stderr, "ERROR: Token buffer full (byte fallback)\n");
                        free(str_buffer);
                        return false;
                    }
                    tokens[(*n_tokens)++] = id;
                }
            }
        }
        str_len = 0;
    }

    // BPE merge loop: repeatedly merge the best pair
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        // Find best pair to merge
        for (int i = 0; i < (*n_tokens - 1); i++) {
            // Fixed: Use snprintf instead of sprintf for safety
            // Check if concatenation would fit in buffer
            size_t len1 = strlen(t->vocab[tokens[i]]);
            size_t len2 = strlen(t->vocab[tokens[i + 1]]);
            if (len1 + len2 + 1 > buffer_size) {
                continue;  // Skip if would overflow
            }

            snprintf(str_buffer, buffer_size, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        // No more merges possible
        if (best_idx == -1) {
            break;
        }

        // Perform merge
        tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--;
    }

    // Add EOS token if requested
    if (eos) {
        if (*n_tokens >= max_tokens) {
            fprintf(stderr, "ERROR: Token buffer full (EOS)\n");
            free(str_buffer);
            return false;
        }
        tokens[(*n_tokens)++] = EOS_TOKEN_ID;
    }

    free(str_buffer);
    return true;
}
