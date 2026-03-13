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
- ✅ **Forward-only ANE kernels** (2 per transformer layer)
- ✅ **Autoregressive text generation** with customizable sampling
- ✅ **Single compilation, unlimited inference steps**
- ✅ **FP16 inference via IOSurface** shared memory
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

Each transformer layer uses 2 ANE kernels:

| Kernel | Function | Weights |
|--------|----------|---------|
| `fwdAttn` | RMSNorm + QKV projection + SDPA + output projection | Wq, Wk, Wv, Wo, rms1, mask |
| `fwdFFN` | RMSNorm + SwiGLU FFN (W1, W3, SiLU, W2) | W1, W2, W3, rms2 |

CPU handles: token embedding lookup, final RMSNorm, classifier head, sampling.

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
# Run with a model (auto-detects configuration)
./ane_inference --model stories110M.bin

# Generate more tokens with custom temperature
./ane_inference --model stories110M.bin --tokens 200 --temp 0.8

# Run Llama 2 7B
./ane_inference --model llama2_7b.bin --tokens 100
```

### CLI Options

- `--model <path>`: Path to model file (llama2.c format, **required**)
- `--tokens <n>`: Number of tokens to generate (default: 100)
- `--temp <f>`: Sampling temperature (default: 1.0)
- `--help`: Show help message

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
mise run test               # Test with default model
mise run format             # Format code
mise run check              # Static analysis
```

## Performance

Performance varies by model size and hardware:

| Model | M4 | M3 | M2 | M1 |
|-------|----|----|----|----|
| Stories110M | ~20ms/tok | ~25ms/tok | ~35ms/tok | ~45ms/tok |
| Llama 2 7B | ~80ms/tok | ~100ms/tok | ~130ms/tok | ~160ms/tok |

*Estimated. Actual performance depends on sequence length and system load.*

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

- No KV caching yet (each generation step processes full sequence)
- Fixed sequence length from model config
- Single-batch inference only
- Grouped Query Attention (GQA) not implemented yet

## Roadmap

- [ ] KV cache support for efficient generation
- [ ] Dynamic/chunked sequence processing
- [ ] Batch inference
- [ ] GQA support (Llama 2 70B, Mistral)
- [ ] Quantization (int8/int4)
- [ ] Tokenizer integration
- [ ] Streaming output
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
