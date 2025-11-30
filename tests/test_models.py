"""
Unit tests for model architectures.
"""

import pytest
import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from models.mobilenet_lstm import MobileNetLSTMModel
from models.efficientnet_transformer import EfficientNetTransformerModel


def test_mobilenet_lstm_creation():
    """Test MobileNet-LSTM model can be created."""
    model = MobileNetLSTMModel(vocab_size=1000, max_seq_length=50)
    assert model is not None
    assert model.vocab_size == 1000
    assert model.max_seq_length == 50


def test_mobilenet_lstm_forward():
    """Test MobileNet-LSTM forward pass."""
    model = MobileNetLSTMModel(vocab_size=1000, max_seq_length=50)
    model.eval()
    
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    target_sequences = torch.randint(0, 1000, (batch_size, 50))
    
    with torch.no_grad():
        predictions = model(images, target_sequences)
    
    assert predictions.shape == (batch_size, 50, 1000)


def test_mobilenet_lstm_generate():
    """Test MobileNet-LSTM generation."""
    model = MobileNetLSTMModel(vocab_size=1000, max_seq_length=50)
    model.eval()
    
    images = torch.randn(1, 3, 224, 224)
    
    with torch.no_grad():
        generated = model.generate(images, max_length=20)
    
    assert generated.shape[0] == 1
    assert generated.shape[1] <= 20


def test_efficientnet_transformer_creation():
    """Test EfficientNet-Transformer model can be created."""
    model = EfficientNetTransformerModel(vocab_size=1000, max_seq_length=50)
    assert model is not None
    assert model.vocab_size == 1000
    assert model.max_seq_length == 50


def test_efficientnet_transformer_forward():
    """Test EfficientNet-Transformer forward pass."""
    model = EfficientNetTransformerModel(vocab_size=1000, max_seq_length=50)
    model.eval()
    
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    target_sequences = torch.randint(0, 1000, (batch_size, 50))
    
    with torch.no_grad():
        predictions = model(images, target_sequences)
    
    assert predictions.shape == (batch_size, 50, 1000)


def test_efficientnet_transformer_generate():
    """Test EfficientNet-Transformer generation."""
    model = EfficientNetTransformerModel(vocab_size=1000, max_seq_length=50)
    model.eval()
    
    images = torch.randn(1, 3, 224, 224)
    
    with torch.no_grad():
        generated = model.generate(images, max_length=20)
    
    assert generated.shape[0] == 1
    assert generated.shape[1] <= 20


def test_model_size():
    """Test model size calculation."""
    model = MobileNetLSTMModel(vocab_size=1000, max_seq_length=50)
    size_mb = model.get_model_size_mb()
    assert size_mb > 0
    assert size_mb < 100  # Should be reasonable size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
