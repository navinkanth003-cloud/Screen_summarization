"""
Quantize models to reduce size using PyTorch quantization.
"""

import torch
import torch.quantization
from pathlib import Path
import argparse
import sys

sys.path.append(str(Path(__file__).parent.parent))

from models.mobilenet_lstm import MobileNetLSTMModel
from models.efficientnet_transformer import EfficientNetTransformerModel


def quantize_model(model_path, model_type, output_path, device='cpu'):
    """
    Quantize model to INT8.
    
    Args:
        model_path: Path to model checkpoint
        model_type: Type of model
        output_path: Path to save quantized model
        device: Device to run on
    
    Returns:
        Quantized model
    """
    print(f"\n📦 Quantizing {model_type}...")
    
    # Load model
    if model_type == "mobilenet_lstm":
        model, checkpoint = MobileNetLSTMModel.load_checkpoint(model_path, device=device)
    elif model_type == "efficientnet_transformer":
        model, checkpoint = EfficientNetTransformerModel.load_checkpoint(model_path, device=device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.eval()
    
    # Get original size
    original_size = model.get_model_size_mb()
    print(f"Original model size: {original_size:.2f} MB")
    
    # Quantize model (dynamic quantization for LSTM/Transformer layers)
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear, torch.nn.LSTM, torch.nn.LSTMCell},
        dtype=torch.qint8
    )
    
    # Get quantized size
    quantized_size = quantized_model.get_model_size_mb()
    print(f"Quantized model size: {quantized_size:.2f} MB")
    print(f"Size reduction: {(1 - quantized_size/original_size)*100:.1f}%")
    
    # Save quantized model
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'model_state_dict': quantized_model.state_dict(),
        'vocab_size': model.vocab_size,
        'max_seq_length': model.max_seq_length,
        'quantized': True,
        'original_checkpoint': str(model_path)
    }, output_path)
    
    print(f"✅ Quantized model saved to {output_path}")
    
    return quantized_model


def verify_quantization(original_path, quantized_path, model_type, num_samples=10):
    """
    Verify quantized model maintains acceptable accuracy.
    
    Args:
        original_path: Path to original model
        quantized_path: Path to quantized model
        model_type: Type of model
        num_samples: Number of samples to test
    """
    print(f"\n🔍 Verifying quantization...")
    
    # Load both models
    if model_type == "mobilenet_lstm":
        original_model, _ = MobileNetLSTMModel.load_checkpoint(original_path)
        quantized_model, _ = MobileNetLSTMModel.load_checkpoint(quantized_path)
    else:
        original_model, _ = EfficientNetTransformerModel.load_checkpoint(original_path)
        quantized_model, _ = EfficientNetTransformerModel.load_checkpoint(quantized_path)
    
    original_model.eval()
    quantized_model.eval()
    
    # Test on random inputs
    matches = 0
    total = num_samples
    
    with torch.no_grad():
        for _ in range(num_samples):
            # Random input
            test_input = torch.randn(1, 3, 224, 224)
            
            # Generate with both models
            original_output = original_model.generate(test_input, max_length=20)
            quantized_output = quantized_model.generate(test_input, max_length=20)
            
            # Check if outputs match
            if torch.equal(original_output, quantized_output):
                matches += 1
    
    match_rate = matches / total * 100
    print(f"Output match rate: {match_rate:.1f}%")
    
    if match_rate > 80:
        print("✅ Quantization verification passed!")
    else:
        print("⚠️  Warning: Low match rate, quantization may affect accuracy")


def main():
    """Main quantization function."""
    parser = argparse.ArgumentParser(description="Quantize screen summarization model")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--model_type", type=str, required=True,
                       choices=["mobilenet_lstm", "efficientnet_transformer"],
                       help="Type of model")
    parser.add_argument("--output", type=str, default=None,
                       help="Output path for quantized model")
    parser.add_argument("--verify", action="store_true",
                       help="Verify quantization quality")
    
    args = parser.parse_args()
    
    # Set output path
    if args.output is None:
        model_path = Path(args.model_path)
        args.output = model_path.parent / f"{model_path.stem}_quantized.pt"
    
    # Quantize model
    quantized_model = quantize_model(
        model_path=args.model_path,
        model_type=args.model_type,
        output_path=args.output
    )
    
    # Verify if requested
    if args.verify:
        verify_quantization(
            original_path=args.model_path,
            quantized_path=args.output,
            model_type=args.model_type
        )
    
    print("\n✅ Quantization complete!")


if __name__ == "__main__":
    main()
