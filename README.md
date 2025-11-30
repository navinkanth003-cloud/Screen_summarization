# Mobile Screen Summarization

A lightweight deep learning system that generates natural language summaries from mobile UI screenshots, optimized for deployment on mobile devices.

## 🎯 Project Overview

This project develops and compares two deep learning models that automatically generate concise, natural language descriptions of mobile app screenshots. The models are designed to meet strict mobile deployment constraints:

- **Model Size**: < 2MB
- **Inference Time**: < 50ms
- **Accuracy**: > 90%

## 📊 Dataset

- **Screen2Words**: 112,085 human-annotated summaries for 22,417 unique UI screens
- **Rico Dataset**: UI screenshots and metadata from 9,300+ Android apps

## 🏗️ Model Architectures

### Model 1: MobileNetV3-Small + LSTM
- MobileNetV3-Small encoder (pretrained on ImageNet)
- LSTM decoder with attention mechanism
- Optimized for minimal size and fast inference

### Model 2: EfficientNet-Lite0 + Transformer
- EfficientNet-Lite0 encoder
- Lightweight 2-layer transformer decoder
- Modern architecture with attention

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
cd Screen_Summarization

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

```bash
# Download Screen2Words dataset and Rico screenshots
python data/download_datasets.py
```

### Train Models

```bash
# Train Model 1 (MobileNetV3 + LSTM)
python training/train.py --model mobilenet_lstm --epochs 50

# Train Model 2 (EfficientNet + Transformer)
python training/train.py --model efficientnet_transformer --epochs 50
```

### Optimize Models

```bash
# Quantize models to INT8 for <2MB size
python optimization/quantize.py --model_path checkpoints/model1_best.h5
python optimization/quantize.py --model_path checkpoints/model2_best.h5
```

### Evaluate & Compare

```bash
# Benchmark both models
python evaluation/benchmark.py --model_path models/quantized_model1.tflite
python evaluation/benchmark.py --model_path models/quantized_model2.tflite

# Generate comparison report
python evaluation/compare_models.py --output docs/evaluation_report.md
```

### Run Demo App

```bash
# Launch web demo
python demo/app.py
```

## 📁 Project Structure

```
Screen_Summarization/
├── data/                      # Data pipeline
│   ├── download_datasets.py   # Dataset download script
│   ├── preprocess.py          # Preprocessing pipeline
│   └── dataset.py             # Dataset classes
├── models/                    # Model architectures
│   ├── base_model.py          # Abstract base class
│   ├── mobilenet_lstm.py      # Model 1
│   └── efficientnet_transformer.py  # Model 2
├── training/                  # Training pipeline
│   ├── train.py               # Main training script
│   └── config.py              # Hyperparameters
├── optimization/              # Model optimization
│   ├── quantize.py            # Quantization
│   └── prune.py               # Pruning
├── evaluation/                # Evaluation & benchmarking
│   ├── metrics.py             # Evaluation metrics
│   ├── benchmark.py           # Performance benchmarking
│   └── compare_models.py      # Model comparison
├── demo/                      # Demo application
│   ├── app.py                 # Web demo
│   └── static/                # Static assets
├── docs/                      # Documentation
│   ├── model_architecture.md
│   ├── training_process.md
│   └── evaluation_report.md
├── tests/                     # Unit tests
├── checkpoints/               # Model checkpoints
├── models/                    # Optimized models
└── requirements.txt           # Dependencies
```

## 📈 Evaluation Metrics

- **BLEU Score**: Standard metric for text generation quality
- **ROUGE-L**: Recall-oriented metric for summary quality
- **METEOR**: Semantic similarity metric
- **Accuracy**: Exact match percentage
- **Inference Time**: Average time per prediction
- **Model Size**: Size in MB

## 🎨 Demo App

The demo app provides:
- Screenshot upload interface
- Real-time inference with both models
- Side-by-side comparison
- Inference time display
- Confidence scores

## 📚 References

- [Screen2Words Dataset](https://github.com/google-research-datasets/screen2words)
- [Rico Dataset](https://interactionmining.org/rico)
- [Screen2Words Paper (UIST'21)](https://dl.acm.org/doi/10.1145/3472749.3474765)

## 📄 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
