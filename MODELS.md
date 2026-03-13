# Supported Models Guide

This document explains which models you can run and how to get them.

## Quick Reference

| Model | Parameters | Memory | Speed (M4) | Use Case |
|-------|-----------|--------|------------|----------|
| Stories15M | 15M | ~60 MB | ~5ms/tok | Testing, development |
| Stories42M | 42M | ~170 MB | ~12ms/tok | Fast inference |
| Stories110M | 110M | ~440 MB | ~20ms/tok | Balanced |
| Llama 2 7B | 6.7B | ~13.4 GB | ~80ms/tok | Production |
| Llama 2 13B | 13B | ~26 GB | ~150ms/tok | High quality |

## Stories Models

TinyStories models are small, fast, and perfect for testing. They generate simple children's stories.

### Download

```bash
# Stories110M (recommended for testing)
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin

# Stories42M (faster)
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin

# Stories15M (fastest)
wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
```

### Run

```bash
./ane_inference --model stories110M.bin --tokens 100
```

### Hardware Requirements

- **Any M-series Mac** with 8GB+ RAM
- Works on M1, M2, M3, M4 (all variants)

## Llama 2 Models

Production-quality models from Meta. Require more memory but generate high-quality text.

### Getting Llama 2 Weights

#### Option 1: Convert from Meta weights

1. Request official Llama 2 weights from Meta: https://ai.meta.com/resources/models-and-libraries/llama-downloads/

2. Clone llama2.c and convert:
```bash
git clone https://github.com/karpathy/llama2.c.git
cd llama2.c

# Convert 7B model
python export.py llama2_7b.bin --meta-llama /path/to/llama-2-7b

# Convert 13B model
python export.py llama2_13b.bin --meta-llama /path/to/llama-2-13b
```

#### Option 2: Pre-converted weights

Some community members have shared pre-converted llama2.c format weights on Hugging Face. Search for "llama2.c format" on HuggingFace.

### Run Llama 2 7B

```bash
./ane_inference --model llama2_7b.bin --tokens 100 --temp 0.8
```

### Hardware Requirements

**Llama 2 7B:**
- Minimum: 16GB unified memory (M3/M4 base)
- Recommended: 24GB+ (M3 Pro, M4 Pro, M3 Max, M4 Max)
- Works on: M3, M4 (16GB+), M2 Ultra, M1 Ultra

**Llama 2 13B:**
- Minimum: 24GB unified memory
- Recommended: 32GB+ (M3 Max, M4 Max with upgraded RAM)
- Works on: M3 Max (36GB+), M4 Max (36GB+), M2 Ultra, M1 Ultra

## Model Architecture

All supported models use the Llama-2 architecture:

### Stories15M
```
Dimension: 288
Hidden: 768
Layers: 6
Heads: 12
Vocab: 32000
Seq length: 256
```

### Stories42M
```
Dimension: 512
Hidden: 1376
Layers: 8
Heads: 8
Vocab: 32000
Seq length: 256
```

### Stories110M
```
Dimension: 768
Hidden: 2048
Layers: 12
Heads: 12
Vocab: 32000
Seq length: 256
```

### Llama 2 7B
```
Dimension: 4096
Hidden: 11008
Layers: 32
Heads: 32
Vocab: 32000
Seq length: 4096
```

### Llama 2 13B
```
Dimension: 5120
Hidden: 13824
Layers: 40
Heads: 40
Vocab: 32000
Seq length: 4096
```

## Model File Format

All models must be in **llama2.c format**:

1. **Header** (28 bytes):
   ```c
   struct {
       int dim;            // Model dimension
       int hidden_dim;     // FFN hidden dimension
       int n_layers;       // Number of transformer layers
       int n_heads;        // Number of attention heads
       int n_kv_heads;     // KV heads (for GQA, not used yet)
       int vocab_size;     // Vocabulary size (negative = shared classifier)
       int seq_len;        // Maximum sequence length
   }
   ```

2. **Weights** (FP32):
   - Token embeddings: `[vocab_size, dim]`
   - Per-layer weights (all layers):
     - RMSNorm weights: `rms_att[dim], rms_ffn[dim]`
     - Attention: `Wq, Wk, Wv, Wo` (each `[dim, dim]`)
     - FFN: `W1[hidden, dim], W2[dim, hidden], W3[hidden, dim]`
   - Final RMSNorm: `[dim]`
   - Classifier (if separate): `[vocab_size, dim]`

## Performance Tips

### For faster inference:
- Use Stories models instead of Llama 2
- Lower the sequence length (compile-time)
- Use temperature = 1.0 (no extra softmax computation)
- Close other apps to free memory

### For better quality:
- Use Llama 2 7B or 13B
- Adjust temperature (0.7-0.9 for more focused, 1.0-1.2 for creative)
- Generate more tokens

### Memory optimization:
- If running out of memory, try a smaller model
- Close browser/other memory-intensive apps
- Monitor with Activity Monitor

## Troubleshooting

### "Cannot open model file"
- Check the file path is correct
- Make sure the file exists: `ls -lh model.bin`

### "Config mismatch" or "Failed to read config"
- File is not in llama2.c format
- File might be corrupted, try re-downloading

### "Model may not fit in memory"
- Your Mac doesn't have enough unified memory
- Try a smaller model (e.g., Stories110M instead of Llama 2 7B)
- Close other applications

### Slow performance
- Normal for large models on base Macs
- Consider using a smaller model
- Check Activity Monitor for memory pressure

### Compilation fails
- Make sure you have macOS 15+
- Check you're on Apple Silicon (M1/M2/M3/M4)
- Try `mise run clean && mise run build`

## Creating Custom Models

You can train your own Llama-2 architecture models and export them to llama2.c format:

1. Train using any framework (PyTorch, etc.)
2. Use llama2.c's `export.py` to convert
3. Or write your own exporter following the format above

The inference engine will automatically adapt to your model's dimensions!
