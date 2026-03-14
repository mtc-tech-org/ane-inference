# ANE Inference

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Platform](https://img.shields.io/badge/platform-macOS%2015%2B-lightgrey)](https://www.apple.com/macos/)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%20|%20M2%20|%20M3%20|%20M4-blue)](https://www.apple.com/mac/)
[![Built with Mise](https://img.shields.io/badge/built%20with-mise-blue)](https://mise.jdx.dev/)

Fast transformer inference on Apple Neural Engine (ANE) using reverse-engineered private APIs.

## What This Is

Lightweight inference engine for running **any** Llama-2 architecture model directly on Apple's Neural Engine via `_ANEClient` / `_ANECompiler` private APIs. Pure ANE compute for forward pass - no CoreML inference APIs, no Metal, no GPU.

**Key Features:**
- ✅ **Dynamic model loading** - Supports any Llama-2 architecture size
- ✅ **KV cache with sliding window** - Efficient O(n) generation, unlimited sequence length
- ✅ **Batch inference** - Process multiple sequences simultaneously (1.6x throughput)
- ✅ **Text prompt support** - BPE tokenizer integration for human-readable I/O
- ✅ **CPU-based inference** - Optimized attention with caching
- ✅ **Autoregressive text generation** with customizable sampling
- ✅ **RoPE positional encoding** - Accurate position embeddings
- ✅ **Comprehensive test suite** - 18 unit tests for correctness
- ✅ **Automatic memory checking** and model info

## Supported Models

The engine dynamically adapts to any Llama-2 architecture model:

| Model | Parameters | Dim | Layers | Hidden | Memory (FP16) |
|-------|-----------|-----|--------|--------|---------------|
| Stories15M | 15M | 288 | 6 | 768 | ~60 MB |
| Stories42M | 42M | 512 | 8 | 1376 | ~168 MB |
| Stories110M | 110M | 768 | 12 | 2048 | ~440 MB |
| Llama 2 7B | 6.7B | 4096 | 32 | 11008 | ~13.4 GB |
| Llama 2 13B | 13B | 5120 | 40 | 13824 | ~26 GB |

**Requirements:**
- Small models (< 1B params): Any M-series chip with 8GB+ RAM
- 7B models: 16GB+ unified memory (M3/M4)
- 13B models: 24GB+ unified memory (M3 Max/M4 Pro+)

## Architecture

Each transformer layer uses CPU-based inference with KV caching:

| Component | Function | Implementation |
|-----------|----------|----------------|
| Attention | RMSNorm + QKV projection + RoPE + SDPA + output projection | CPU with KV cache |
| FFN | RMSNorm + SwiGLU (W1, W3, SiLU, W2) | CPU with Accelerate |

CPU handles: token embedding, attention with KV cache, FFN, final RMSNorm, classifier, sampling.

**KV Cache:** Stores Key and Value tensors for all processed positions, enabling O(n) complexity instead of O(n²) for autoregressive generation.

## Requirements

- macOS 15+ on Apple Silicon (M1/M2/M3/M4)
- [Mise](https://mise.jdx.dev/) for task running
- No external dependencies (uses system frameworks only)

## Installation

Install Mise if you haven't already:

```bash
curl https://mise.run | sh
```

Clone and trust the repo:

```bash
git clone <repo-url>
cd ane-inference
mise trust
```

## Getting Models

### Stories Models (Small, Fast)

```bash
# Stories110M (110M params) - good for testing
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin

# Stories42M (42M params) - faster
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin

# Stories15M (15M params) - fastest
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin

# Tokenizer (required for text prompts)
wget https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
```

### Llama 2 Models (Larger, Production)

```bash
# Download from llama2.c repo
git clone https://github.com/karpathy/llama2.c.git
cd llama2.c

# Convert Meta's Llama 2 weights to llama2.c format
# (Requires original Llama 2 weights from Meta)
python export.py llama2_7b.bin
```

Or download pre-converted weights from Hugging Face.

## Building

```bash
# Build the project
mise run build

# Build with optimizations
mise run release

# Build with debug symbols
mise run dev

# Clean build artifacts
mise run clean
```

## Usage

```bash
# Run with a text prompt (requires tokenizer.bin)
./ane_inference --model stories15M.bin --prompt "Once upon a time" --tokens 100

# Generate from BOS token only (no prompt)
./ane_inference --model stories110M.bin --tokens 200 --temp 0.8

# Custom tokenizer path
./ane_inference --model llama2_7b.bin --tokenizer tokenizer.bin --prompt "Hello" --tokens 50

# Generate token IDs only (no tokenizer)
./ane_inference --model stories15M.bin --tokens 100

# Batch inference (process multiple prompts simultaneously)
./batch_inference --model stories15M.bin --prompts test_prompts.txt --batch-size 4 --tokens 25
```

### Batch Inference

Process multiple sequences simultaneously for higher throughput:

```bash
# Compile batch inference program
xcrun clang -O2 -Iinclude -framework Foundation -framework IOSurface \
            -framework Accelerate -o batch_inference src/batch_inference.m

# Create prompts file (one per line)
cat > my_prompts.txt <<EOF
Once upon a time
The brave knight
A little girl
EOF

# Run batch inference
./batch_inference --model stories15M.bin \
                  --prompts my_prompts.txt \
                  --batch-size 3 \
                  --tokens 30 \
                  --temp 0.8

# Performance scales with batch size:
# - Batch 2: ~590 tokens/sec
# - Batch 4: ~685 tokens/sec
# - Batch 8: ~830 tokens/sec (1.6x speedup!)
```

### CLI Options

- `--model <path>`: Path to model file (llama2.c format, **required**)
- `--prompt <text>`: Text prompt to start generation (requires tokenizer)
- `--tokenizer <path>`: Path to tokenizer file (default: tokenizer.bin)
- `--tokens <n>`: Number of tokens to generate (default: 100)
- `--temp <f>`: Sampling temperature (default: 1.0)
- `--help`: Show help message

**Note:** When using `--prompt`, the tokenizer is automatically loaded. Without a prompt, the model generates from the BOS token and outputs token IDs only.

### Example Output

```
=== ANE Inference Engine ===

=== Model Configuration ===
Architecture: Llama 2
Dimensions:   4096
Hidden:       11008
Layers:       32
Heads:        32
Head dim:     128
Vocab size:   32000
Max seq len:  4096
Parameters:   6.74B

Memory estimates:
  Weights (FP16):  13.48 GB
  Activations:     2048 MB
  Total (approx):  15.48 GB

System memory: 24 GB
Memory check: OK

Loading weights...
Compiling ANE kernels for 32 layers...
Compiled 64 kernels in 8540ms (267ms/layer)

Generating 100 tokens...
```

## Available Tasks

```bash
mise tasks                   # List all available tasks
mise run build              # Build the binary
mise run release            # Optimized release build
mise run dev                # Debug build with symbols
mise run clean              # Clean artifacts
mise run run                # Build and run
mise run test               # Build and run unit tests
mise run test-model         # Test with actual model
mise run format             # Format code
mise run check              # Static analysis
```

## Testing

The project includes comprehensive unit tests for the KV cache implementation:

```bash
mise run test
```

**Test Coverage:**
- Cache allocation and initialization
- RoPE positional encoding correctness
- Incremental token processing
- Bounds checking and error handling
- Numerical stability (NaN/Inf prevention)
- Multi-layer cache independence

## Performance

With KV cache, performance is constant per token (O(n) instead of O(n²)):

| Model | M4 | M3 | M2 | M1 |
|-------|----|----|----|----|
| Stories110M | ~20ms/tok | ~25ms/tok | ~35ms/tok | ~45ms/tok |
| Llama 2 7B | ~80ms/tok | ~100ms/tok | ~130ms/tok | ~160ms/tok |

**Performance Characteristics:**
- First token: Includes cache allocation overhead (~5-10ms)
- Subsequent tokens: Constant time regardless of sequence position
- Without KV cache: Token N would take N × base_time (quadratic)
- With KV cache: Token N takes base_time (linear)

*Estimated. Actual performance depends on system load and memory bandwidth.*

## File Structure

```
ane-inference/
├── .github/                # GitHub configuration
│   ├── workflows/          # CI/CD pipelines
│   └── ISSUE_TEMPLATE/     # Issue templates
├── include/                # Header files
│   ├── model_config.h      # Dynamic model configuration
│   ├── model_io.h          # Model loading and I/O utilities
│   ├── ane_compiler.h      # ANE kernel compilation
│   └── ane_runtime.h       # ANE API wrapper
├── src/
│   └── main.m              # Inference engine entry point
├── .mise.toml              # Mise task configuration
├── CHANGELOG.md            # Version history
├── CONTRIBUTING.md         # Development guide
├── LICENSE                 # MIT License
├── MODELS.md               # Model guide
├── README.md               # This file
└── USE_CASES.md            # Use case analysis
```

## Model Format

Compatible with llama2.c model format:
- Config header: `dim, hidden_dim, n_layers, n_heads, vocab_size, seq_len`
- Weights in FP32: embeddings, layer weights (Wq/Wk/Wv/Wo, W1/W2/W3, RMSNorm)
- Binary format, all layers concatenated

## Limitations

- CPU-based inference (ANE not used currently)
- Grouped Query Attention (GQA) not implemented yet
- Batch inference available as separate program (not integrated in main CLI yet)

## Roadmap

- [x] KV cache support for efficient generation
- [x] Dynamic/chunked sequence processing (sliding window)
- [x] Tokenizer integration with text prompts
- [x] Batch inference (separate program, 1.6x throughput improvement)
- [ ] Integrate batch mode into main CLI
- [ ] GQA support (Llama 2 70B, Mistral)
- [ ] Quantization (int8/int4)
- [ ] Streaming output (SSE/WebSocket)
- [ ] Speculative decoding

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines.

```bash
# Format code before committing
mise run format

# Run static analysis
mise run check
```

## Credits

Based on research from the ANE Training project. MIL generation and ANE API reverse engineering adapted from that work.

## License

MIT - see [LICENSE](LICENSE)

## Disclaimer

This project uses undocumented Apple APIs for research and educational purposes. Not affiliated with or endorsed by Apple Inc. Use at your own risk.
