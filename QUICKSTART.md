# Screen Summarization Project - Quick Start Guide

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
python data/download_datasets.py
```

This will download:
- Screen2Words dataset (~100MB)
- Rico UI screenshots (~10GB) - **This may take a while!**

### 3. Preprocess Data

```bash
python data/preprocess.py
```

This creates:
- Resized images (224×224)
- Tokenized summaries
- Train/dev/test splits
- Vocabulary file

### 4. Train Models

```bash
# Train Model 1 (MobileNet-LSTM)
python training/train.py --model mobilenet_lstm --epochs 50

# Train Model 2 (EfficientNet-Transformer)
python training/train.py --model efficientnet_transformer --epochs 50
```

**Note**: Training takes ~100-125 hours on GPU. Use `--test_mode` for quick testing.

### 5. Quantize Models

```bash
# Quantize Model 1
python optimization/quantize.py --model_path checkpoints/mobilenet_lstm_best.pt --model_type mobilenet_lstm

# Quantize Model 2
python optimization/quantize.py --model_path checkpoints/efficientnet_transformer_best.pt --model_type efficientnet_transformer
```

### 6. Benchmark Models

```bash
# Benchmark Model 1
python evaluation/benchmark.py --model_path checkpoints/mobilenet_lstm_best_quantized.pt --model_type mobilenet_lstm --output results_model1.json

# Benchmark Model 2
python evaluation/benchmark.py --model_path checkpoints/efficientnet_transformer_best_quantized.pt --model_type efficientnet_transformer --output results_model2.json
```

### 7. Compare Models

```bash
python evaluation/compare_models.py --results results_model1.json results_model2.json --output docs/evaluation_report.md
```

### 8. Run Demo App

```bash
python demo/app.py
```

Then open http://localhost:7860 in your browser.

## 📋 Project Structure

```
Screen_Summarization/
├── data/                   # Data pipeline
├── models/                 # Model architectures
├── training/               # Training scripts
├── optimization/           # Model optimization
├── evaluation/             # Evaluation & benchmarking
├── demo/                   # Demo application
├── docs/                   # Documentation
├── tests/                  # Unit tests
├── checkpoints/            # Model checkpoints
└── datasets/               # Downloaded data
```

## 🎯 KPI Requirements

- ✅ Model size < 2MB
- ✅ Inference time < 50ms
- ✅ Accuracy > 90%

## 📚 Documentation

- [Model Architecture](docs/model_architecture.md)
- [Training Process](docs/training_process.md)
- [Evaluation Report](docs/evaluation_report.md)

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_models.py -v
```

## 💡 Tips

1. **GPU Recommended**: Training on CPU is 20-30x slower
2. **Disk Space**: Ensure 15GB+ free space for dataset
3. **Memory**: 16GB+ RAM recommended
4. **Test Mode**: Use `--test_mode` flag for quick pipeline verification

## ❓ Troubleshooting

### Dataset Download Fails
- Manually download from [Rico Dataset](https://interactionmining.org/rico)
- Place in `datasets/rico/` directory

### Out of Memory
- Reduce batch size: `--batch_size 16`
- Use gradient accumulation
- Close other applications

### Slow Training
- Enable mixed precision (already enabled by default)
- Reduce model size
- Use smaller dataset for testing

## 📞 Support

For issues or questions, please refer to the documentation in the `docs/` directory.
