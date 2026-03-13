# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.0.1] - 2025-03-13

### Added
- 🚀 **Dynamic model configuration** - Automatically adapts to any Llama-2 architecture
- 🎯 **Multi-model support** - Stories15M, Stories42M, Stories110M, Llama 2 7B, Llama 2 13B
- ⚡ **ANE inference engine** - Pure Apple Neural Engine compute (no CoreML, no Metal)
- 🧠 **Automatic memory checking** - Validates model fits before loading
- 📊 **Model info display** - Shows architecture, parameters, memory requirements
- 🔧 **Mise-based build system** - Modern task runner with multiple build targets
- 📚 **Comprehensive documentation**:
  - README with quick start guide
  - MODELS.md with model specs and download instructions
  - USE_CASES.md with detailed comparison vs cloud APIs
  - CONTRIBUTING.md with development guidelines
- 🤖 **GitHub Actions CI** - Automated builds on macOS 15
- 📝 **Issue and PR templates** - Structured community contributions
- 🎨 **Professional README badges** - License, platform, Apple Silicon support

### Features
- Forward-only ANE kernels (2 per transformer layer)
- FP16 inference via IOSurface shared memory
- Autoregressive text generation with temperature sampling
- Single compilation, unlimited inference steps
- Support for any Llama-2 architecture dimensions
- Channel-first memory layout for ANE efficiency

### Performance
- Stories110M: ~20ms/token on M4
- Llama 2 7B: ~80ms/token on M4
- Compilation: ~8-10s for Llama 2 7B (32 layers)

### Architecture
- Dynamic MIL (Model Intermediate Language) generation
- Runtime dimension-based kernel compilation
- Reverse-engineered ANE private APIs (_ANEClient, _ANECompiler)
- IOSurface-based tensor I/O
- CPU operations: embedding, RMSNorm, classifier, sampling

### Documentation
- Complete model compatibility guide
- Use case analysis with cloud API comparison
- Real-world scenario examples
- Hybrid routing strategies for dev tools
- Model download instructions
- Hardware requirements breakdown

### Requirements
- macOS 15+ on Apple Silicon (M1/M2/M3/M4)
- Mise task runner
- No external dependencies (system frameworks only)

### Known Limitations
- No KV caching (quadratic performance for long sequences)
- Fixed sequence length from model config
- Single-batch inference only
- No GQA (Grouped Query Attention) support yet

### Credits
- Based on ANE Training research project
- MIL generation and ANE API reverse engineering adapted from original work

[0.0.1]: https://github.com/mtc-tech-org/ane-inference/releases/tag/v0.0.1
