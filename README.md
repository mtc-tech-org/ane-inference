# ANE Inference

Fast transformer inference on Apple Neural Engine (ANE) using reverse-engineered private APIs.

## What This Is

Lightweight inference engine for running transformer models directly on Apple's Neural Engine via `_ANEClient` / `_ANECompiler` private APIs. Pure ANE compute for forward pass - no CoreML inference APIs, no Metal, no GPU.

**Current status:**
- Forward-only ANE kernels (2 per transformer layer)
- Support for Llama-2 architecture models
- Autoregressive text generation
- Single compilation, unlimited inference steps
- FP16 inference via IOSurface shared memory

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
# Run inference with a model
mise run run

# Or use the binary directly after building
./ane_inference --model path/to/stories110M.bin --tokens 100 --temp 0.8
```

### Available Tasks

```bash
mise tasks                    # List all available tasks
mise run build               # Build the binary
mise run clean               # Clean artifacts
mise run run                 # Build and run
mise run test                # Run with test model
mise run release             # Build optimized release
mise run dev                 # Build with debug symbols
mise run format              # Format code
mise run check               # Run static analysis
```

## CLI Options

- `--model <path>`: Path to model file (llama2.c format)
- `--tokens <n>`: Number of tokens to generate (default: 100)
- `--temp <f>`: Sampling temperature (default: 1.0)

## File Structure

```
├── include/
│   ├── ane_runtime.h       # ANE API wrapper (compile, eval, IOSurface)
│   ├── ane_mil_gen.h       # MIL program generation
│   ├── stories_config.h    # Model config and structures
│   ├── stories_io.h        # I/O utilities
│   ├── stories_cpu_ops.h   # CPU operations
│   └── stories_mil.h       # MIL generation helpers
├── src/
│   └── main.m              # Entry point
├── .mise.toml              # Mise configuration
├── Makefile                # Legacy make support
└── README.md
```

## Model Format

Compatible with llama2.c model format:
- Config header: dim, hidden_dim, n_layers, n_heads, vocab_size, seq_len
- Weights in fp32: embeddings, layer weights (Wq/Wk/Wv/Wo, W1/W2/W3, RMSNorm)

## Performance

TBD - will benchmark on M4

## Limitations

- No KV caching yet (each generation step processes full sequence)
- Fixed sequence length at compile time (256)
- Single-batch inference only
- Requires recompilation when loading different model sizes

## Roadmap

- [ ] KV cache support for efficient generation
- [ ] Dynamic sequence length
- [ ] Batch inference
- [ ] Support for more model architectures
- [ ] Quantization (int8/int4)
- [ ] Tokenizer integration
- [ ] Streaming output

## Development

```bash
# Format code
mise run format

# Run static analysis
mise run check
```

## Credits

Based on research from the ANE Training project.

## License

MIT - see [LICENSE](LICENSE)

## Disclaimer

This project uses undocumented Apple APIs for research and educational purposes. Not affiliated with or endorsed by Apple Inc. Use at your own risk.
