# Training Process Documentation

## Overview

This document describes the training methodology, hyperparameters, and optimization strategies used for the screen summarization models.

## Dataset Preparation

### Screen2Words Dataset
- **Total samples**: 112,085 summaries for 22,417 unique screens
- **Train split**: ~70% (~15,700 screens)
- **Dev split**: ~15% (~3,350 screens)
- **Test split**: ~15% (~3,350 screens)

### Preprocessing Steps

1. **Image Processing**
   - Resize to 224×224 (standard for MobileNet/EfficientNet)
   - Normalize to [0, 1]
   - Convert to RGB format

2. **Text Processing**
   - Tokenize summaries (simple whitespace splitting)
   - Build vocabulary (min frequency = 2)
   - Add special tokens: `<PAD>`, `<START>`, `<END>`, `<UNK>`
   - Pad/truncate to max_length = 50

3. **Data Augmentation**
   - Random horizontal flip (50% probability)
   - Random brightness adjustment (±20%)

## Training Configuration

### Model 1: MobileNet-LSTM

```python
{
    "model_name": "mobilenet_lstm",
    "embed_dim": 256,
    "hidden_dim": 512,
    "dropout": 0.3,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "batch_size": 32,
    "num_epochs": 50,
    "grad_clip": 5.0
}
```

### Model 2: EfficientNet-Transformer

```python
{
    "model_name": "efficientnet_transformer",
    "embed_dim": 256,
    "num_heads": 4,
    "num_layers": 2,
    "dim_feedforward": 512,
    "dropout": 0.1,
    "learning_rate": 5e-5,
    "weight_decay": 1e-5,
    "batch_size": 32,
    "num_epochs": 50,
    "grad_clip": 5.0
}
```

## Training Pipeline

### 1. Initialization
- Load pretrained image encoder (ImageNet weights)
- Initialize decoder randomly (Xavier initialization)
- Create optimizer (AdamW)
- Set up learning rate scheduler

### 2. Training Loop

```python
for epoch in range(num_epochs):
    # Training phase
    for batch in train_loader:
        images, target_sequences = batch
        
        # Forward pass
        predictions = model(images, target_sequences)
        
        # Compute loss (cross-entropy, ignore padding)
        loss = criterion(predictions, target_sequences)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        clip_grad_norm_(model.parameters(), max_norm=5.0)
        
        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()
    
    # Validation phase
    val_loss = validate(model, val_loader)
    
    # Learning rate scheduling
    scheduler.step()
    
    # Early stopping check
    if val_loss < best_val_loss:
        save_checkpoint(model, "best.pt")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break
```

### 3. Optimization Techniques

#### Mixed Precision Training
- **Library**: PyTorch AMP (Automatic Mixed Precision)
- **Benefit**: 2x faster training, 50% less memory
- **Implementation**:
  ```python
  with autocast():
      predictions = model(images, target_sequences)
      loss = criterion(predictions, targets)
  
  scaler.scale(loss).backward()
  scaler.step(optimizer)
  scaler.update()
  ```

#### Gradient Clipping
- **Max norm**: 5.0
- **Purpose**: Prevent exploding gradients
- **Critical for**: LSTM and Transformer models

#### Learning Rate Scheduling
- **Strategy**: Cosine annealing
- **Initial LR**: 1e-4 (LSTM) or 5e-5 (Transformer)
- **Min LR**: 1e-6
- **Warmup**: 5 epochs

### 4. Early Stopping
- **Patience**: 10 epochs
- **Min delta**: 0.001
- **Metric**: Validation loss

### 5. Checkpointing
- Save best model based on validation loss
- Save periodic checkpoints every 5 epochs
- Store optimizer state for resuming training

## Loss Function

### Cross-Entropy Loss
```python
criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore <PAD> token
```

- **Purpose**: Maximize likelihood of correct next token
- **Ignore padding**: Prevents model from learning to predict padding
- **Reduction**: Mean over non-padding tokens

## Evaluation During Training

### Metrics Tracked
1. **Training Loss**: Per-batch and per-epoch average
2. **Validation Loss**: Per-epoch
3. **Learning Rate**: Current value
4. **Gradient Norm**: Monitor for instability

### Logging
- Log every 100 steps during training
- Full epoch summary after each epoch
- Save training history to JSON

## Training Time Estimates

### On GPU (NVIDIA RTX 3080)
- **MobileNet-LSTM**: ~2 hours per epoch
- **EfficientNet-Transformer**: ~2.5 hours per epoch
- **Total training time**: ~100-125 hours (50 epochs)

### On CPU
- **Not recommended**: 20-30x slower
- **Use case**: Small-scale testing only

## Common Issues & Solutions

### 1. Overfitting
- **Symptoms**: Train loss decreases, val loss increases
- **Solutions**:
  - Increase dropout (0.3 → 0.5)
  - Add more data augmentation
  - Reduce model capacity
  - Early stopping

### 2. Underfitting
- **Symptoms**: Both losses high and not decreasing
- **Solutions**:
  - Increase model capacity
  - Reduce dropout
  - Train longer
  - Increase learning rate

### 3. Exploding Gradients
- **Symptoms**: Loss becomes NaN
- **Solutions**:
  - Reduce learning rate
  - Increase gradient clipping threshold
  - Check data preprocessing

### 4. Slow Convergence
- **Symptoms**: Loss decreases very slowly
- **Solutions**:
  - Increase learning rate
  - Use learning rate warmup
  - Check batch size (try 64 or 128)
  - Verify data augmentation isn't too aggressive

## Best Practices

1. **Start Small**: Train on subset first to verify pipeline
2. **Monitor Closely**: Watch for overfitting/underfitting
3. **Save Often**: Checkpoint regularly to prevent data loss
4. **Validate Early**: Run validation after first epoch
5. **Use Mixed Precision**: Faster training with minimal accuracy impact
6. **Freeze Encoder Initially**: Train decoder first, then fine-tune encoder

## Post-Training Steps

1. **Select Best Checkpoint**: Based on validation loss
2. **Evaluate on Test Set**: Compute BLEU, ROUGE, METEOR
3. **Quantize Model**: Reduce size for deployment
4. **Benchmark Performance**: Measure inference time and memory
5. **Generate Samples**: Qualitative evaluation

## Training Commands

```bash
# Train Model 1
python training/train.py --model mobilenet_lstm --epochs 50 --batch_size 32

# Train Model 2
python training/train.py --model efficientnet_transformer --epochs 50 --batch_size 32

# Resume training from checkpoint
python training/train.py --model mobilenet_lstm --resume checkpoints/mobilenet_lstm_epoch_20.pt

# Test mode (quick verification)
python training/train.py --model mobilenet_lstm --test_mode --epochs 2
```

## Expected Results

### MobileNet-LSTM
- **Final train loss**: ~1.5-2.0
- **Final val loss**: ~1.8-2.3
- **Training time**: ~100 hours (50 epochs)

### EfficientNet-Transformer
- **Final train loss**: ~1.3-1.8
- **Final val loss**: ~1.6-2.1
- **Training time**: ~125 hours (50 epochs)

---

**Note**: Actual results may vary based on hardware, data quality, and hyperparameter tuning.
