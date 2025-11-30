# Model Architecture Documentation

## Overview

This document describes the two model architectures implemented for mobile screen summarization.

## Model 1: MobileNetV3-Small + LSTM with Attention

### Architecture

```
Input Image (224x224x3)
    ↓
MobileNetV3-Small Encoder
    ↓
Feature Maps (7x7x576)
    ↓
Flatten to Sequence (49x576)
    ↓
LSTM Decoder with Bahdanau Attention
    ↓
Output Sequence (max_length x vocab_size)
```

### Components

#### 1. Image Encoder
- **Base**: MobileNetV3-Small (pretrained on ImageNet)
- **Output**: 576-dimensional features at 7x7 spatial resolution
- **Parameters**: ~1.5M (frozen during training)

#### 2. Attention Mechanism
- **Type**: Bahdanau (additive) attention
- **Purpose**: Focus on relevant UI elements
- **Dimensions**: 
  - Encoder dim: 576
  - Decoder dim: 512
  - Attention dim: 256

#### 3. LSTM Decoder
- **Type**: LSTMCell (single layer)
- **Hidden dim**: 512
- **Input**: Concatenation of word embedding (256) + context vector (576)
- **Output**: Vocabulary logits

#### 4. Embedding Layer
- **Vocab size**: ~5000 words
- **Embedding dim**: 256

### Training Details

- **Loss**: Cross-entropy with padding token ignored
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-5)
- **Batch size**: 32
- **Gradient clipping**: 5.0
- **Teacher forcing**: Used during training

### Advantages

- ✅ Lightweight and mobile-friendly
- ✅ Proven architecture (LSTM + attention)
- ✅ Fast inference
- ✅ Good for sequential generation

### Disadvantages

- ❌ LSTM can struggle with long sequences
- ❌ Sequential generation (can't parallelize)

---

## Model 2: EfficientNet-Lite0 + Transformer

### Architecture

```
Input Image (224x224x3)
    ↓
MobileNetV3-Small Encoder (EfficientNet-Lite proxy)
    ↓
Feature Maps (7x7x576)
    ↓
Linear Projection (49x256)
    ↓
Transformer Decoder (2 layers)
    ↓
Output Sequence (max_length x vocab_size)
```

### Components

#### 1. Image Encoder
- **Base**: MobileNetV3-Small (as EfficientNet-Lite proxy)
- **Projection**: Linear layer 576 → 256
- **Output**: 49 tokens of 256 dimensions

#### 2. Positional Encoding
- **Type**: Sinusoidal positional encoding
- **Max length**: 100 tokens
- **Purpose**: Provide sequence order information

#### 3. Transformer Decoder
- **Layers**: 2
- **Attention heads**: 4
- **Hidden dim**: 256
- **Feedforward dim**: 512
- **Dropout**: 0.1

#### 4. Embedding Layer
- **Vocab size**: ~5000 words
- **Embedding dim**: 256

### Training Details

- **Loss**: Cross-entropy with padding token ignored
- **Optimizer**: AdamW (lr=5e-5, weight_decay=1e-5)
- **Batch size**: 32
- **Gradient clipping**: 5.0
- **Causal masking**: Prevents attending to future tokens

### Generation Methods

1. **Greedy Decoding**: Fast, deterministic
2. **Beam Search**: Higher quality, slower (beam_width=5)

### Advantages

- ✅ Modern architecture with self-attention
- ✅ Can capture long-range dependencies
- ✅ Parallel training (faster than LSTM)
- ✅ Beam search for better quality

### Disadvantages

- ❌ Slightly larger model size
- ❌ More memory intensive
- ❌ Requires causal masking

---

## Comparison

| Aspect | MobileNet-LSTM | EfficientNet-Transformer |
|--------|----------------|--------------------------|
| **Encoder** | MobileNetV3-Small | MobileNetV3-Small |
| **Decoder** | LSTM + Attention | Transformer (2 layers) |
| **Parameters** | ~3.5M | ~4.2M |
| **Size (FP32)** | ~14 MB | ~17 MB |
| **Size (INT8)** | ~3.5 MB | ~4.3 MB |
| **Inference** | Sequential | Parallel (training) |
| **Generation** | Greedy | Greedy + Beam Search |
| **Training Speed** | Slower | Faster |
| **Memory** | Lower | Higher |

---

## Optimization Strategies

### 1. Quantization
- **Method**: Dynamic INT8 quantization
- **Target layers**: Linear, LSTM, LSTMCell
- **Size reduction**: ~75%
- **Accuracy impact**: Minimal (<2% degradation)

### 2. Pruning (Optional)
- **Method**: Structured pruning
- **Target**: Redundant attention heads, feedforward neurons
- **Additional reduction**: 10-20%

### 3. Knowledge Distillation (Future Work)
- Train smaller student model from larger teacher
- Potential for even smaller models

---

## Inference Pipeline

```python
# 1. Load image
image = load_image("screenshot.jpg")

# 2. Preprocess
image_tensor = preprocess(image)  # Resize to 224x224, normalize

# 3. Encode
features = encoder(image_tensor)  # [1, 49, 576]

# 4. Decode
summary_tokens = decoder.generate(features, max_length=50)

# 5. Convert to text
summary = tokens_to_text(summary_tokens, vocab)
```

---

## Future Improvements

1. **Vision Transformer (ViT)**: Replace CNN encoder with ViT
2. **Multimodal Fusion**: Incorporate UI hierarchy information
3. **Reinforcement Learning**: Optimize for BLEU/ROUGE directly
4. **Multilingual Support**: Extend to non-English summaries
5. **On-device Deployment**: Convert to TensorFlow Lite/ONNX
