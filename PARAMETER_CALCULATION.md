# Transformer Model Parameter Calculation

## Overview

For a Transformer language model with the following hyperparameters:
- `vocab_size` (V): Vocabulary size
- `d_model` (d): Model dimension / embedding dimension
- `num_layers` (L): Number of Transformer layers
- `num_heads` (h): Number of attention heads
- `d_ff`: Feed-forward hidden dimension
- `context_length`: Maximum sequence length (does not affect parameter count)

## Formula Breakdown

### 1. Token Embeddings
```
Parameters = vocab_size × d_model
           = V × d
```

### 2. Per Transformer Layer

Each Transformer layer contains:

#### a) Multi-Head Self-Attention
- **Q projection**: `d_model × d_model = d²`
- **K projection**: `d_model × d_model = d²`
- **V projection**: `d_model × d_model = d²`
- **Output projection**: `d_model × d_model = d²`

**Attention subtotal**: `4 × d²`

#### b) SwiGLU Feed-Forward Network
- **w1 (gate)**: `d_model × d_ff = d × d_ff`
- **w2 (down projection)**: `d_ff × d_model = d_ff × d`
- **w3 (up projection)**: `d_model × d_ff = d × d_ff`

**FFN subtotal**: `3 × d × d_ff`

#### c) RMSNorm Layers
- **ln1 (pre-attention)**: `d_model = d`
- **ln2 (pre-FFN)**: `d_model = d`

**RMSNorm subtotal**: `2 × d`

**Per-layer total**: `4d² + 3d × d_ff + 2d`

### 3. Final Layer Norm
```
Parameters = d_model = d
```

### 4. Language Model Head
```
Parameters = d_model × vocab_size = d × V
```

### 5. Rotary Positional Encoding (RoPE)
RoPE is **parameter-free** - it uses pre-computed cosine/sine values stored in a buffer, not learned parameters.

## Total Parameter Count

### Including LM Head (total parameters):
```
Total = Token Embeddings + (Per Layer × num_layers) + Final LN + LM Head
      = V × d + L × (4d² + 3d × d_ff + 2d) + d + d × V
      = 2Vd + L × (4d² + 3d × d_ff + 2d) + d
```

### Excluding LM Head (non-embedding parameters):
```
Non-embedding = V × d + L × (4d² + 3d × d_ff + 2d) + d
              = Vd + L × (4d² + 3d × d_ff + 2d) + d
```

**IMPORTANT CLARIFICATION**: The term "non-embedding" is misleading here!

- **What it actually means**: Excluding the **LM head** (output projection), NOT the input embeddings
- **Why**: The LM head (d × V) is often tied with the token embeddings (V × d), so it's counted separately
- **What IS included in "non-embedding"**:
  - ✅ Token embeddings (Vd)
  - ✅ All Transformer layers
  - ✅ Final layer norm (d)
  - ❌ LM head (d × V) - this is what gets excluded

This is what the model's `get_num_params(non_embedding=True)` returns.

The final `d` is the **final layer norm** (`ln_final`) that normalizes the outputs before the LM head.

## Model Architecture Diagram

```
Input Token IDs [batch, seq_len]
         ↓
┌─────────────────────────────────────────┐
│  Token Embeddings (Vd parameters)       │ ← INCLUDED in "non-embedding"
└─────────────────────────────────────────┘
         ↓
    [batch, seq_len, d_model]
         ↓
┌─────────────────────────────────────────┐
│  Transformer Layer 1                    │
│  - RMSNorm (d)                          │
│  - Attention (4d²)                      │ ← INCLUDED in "non-embedding"
│  - RMSNorm (d)                          │
│  - SwiGLU FFN (3d × d_ff)               │
└─────────────────────────────────────────┘
         ↓
        ...
         ↓
┌─────────────────────────────────────────┐
│  Transformer Layer L                    │
└─────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────┐
│  Final RMSNorm (d parameters)           │ ← INCLUDED in "non-embedding"
└─────────────────────────────────────────┘
         ↓
    [batch, seq_len, d_model]
         ↓
┌─────────────────────────────────────────┐
│  LM Head (d × V parameters)             │ ← EXCLUDED from "non-embedding"
└─────────────────────────────────────────┘
         ↓
    [batch, seq_len, vocab_size]
    (logits for next token prediction)
```

## Example Calculations

### Small Model
- V = 10,000
- d = 768
- L = 12
- d_ff = 3,072

```
Non-embedding params = 10,000 × 768 + 12 × (4 × 768² + 3 × 768 × 3,072 + 2 × 768) + 768
                     = 7,680,000 + 12 × (2,359,296 + 7,077,888 + 1,536) + 768
                     = 7,680,000 + 12 × 9,438,720 + 768
                     = 7,680,000 + 113,264,640 + 768
                     = 120,945,408 parameters
                     ≈ 120.9M parameters
```

### Medium Model
- V = 10,000
- d = 1,024
- L = 24
- d_ff = 4,096

```
Non-embedding params = 10,000 × 1,024 + 24 × (4 × 1,024² + 3 × 1,024 × 4,096 + 2 × 1,024) + 1,024
                     = 10,240,000 + 24 × (4,194,304 + 12,582,912 + 2,048) + 1,024
                     = 10,240,000 + 24 × 16,779,264 + 1,024
                     = 10,240,000 + 402,702,336 + 1,024
                     = 412,943,360 parameters
                     ≈ 412.9M parameters
```

### Large Model
- V = 10,000
- d = 1,280
- L = 36
- d_ff = 5,120

```
Non-embedding params = 10,000 × 1,280 + 36 × (4 × 1,280² + 3 × 1,280 × 5,120 + 2 × 1,280) + 1,280
                     = 12,800,000 + 36 × (6,553,600 + 19,660,800 + 2,560) + 1,280
                     = 12,800,000 + 36 × 26,216,960 + 1,280
                     = 12,800,000 + 943,810,560 + 1,280
                     = 956,611,840 parameters
                     ≈ 956.6M parameters
```

## Simplified Formula

For most Transformer models where `d_ff ≈ 4d`, the dominant term is the feed-forward network:

```
Per layer ≈ 4d² + 3d × 4d = 4d² + 12d² = 16d²

Total (non-embedding) ≈ Vd + 16Ld²
```

This shows that parameter count grows quadratically with model dimension and linearly with number of layers.

## Key Insights

1. **No positional encoding parameters**: RoPE is parameter-free (unlike learned positional embeddings)
2. **No biases**: This implementation uses Linear layers without biases
3. **FFN dominates**: For typical configurations, the feed-forward network (3d × d_ff) contains ~75% of the parameters per layer
4. **Attention scaling**: Attention parameters scale as 4d² (quadratic in model dimension)
5. **Layer count**: Total parameters scale linearly with the number of layers

## Verification in Code

You can verify these calculations in Python:

```python
from cs336_basics.model import BasicsTransformerLM

model = BasicsTransformerLM(
    vocab_size=10000,
    context_length=512,
    d_model=768,
    num_layers=12,
    num_heads=12,
    d_ff=3072,
    rope_theta=10000.0
)

print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Non-embedding parameters: {model.get_num_params():,}")
```
