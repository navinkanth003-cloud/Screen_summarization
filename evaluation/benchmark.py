"""
Benchmark models for size, inference time, and memory usage.
"""

import torch
import time
import numpy as np
from pathlib import Path
import json
import argparse
import sys
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from models.mobilenet_lstm import MobileNetLSTMModel
from models.efficientnet_transformer import EfficientNetTransformerModel
from data.dataset import create_dataloaders, load_vocabulary
from evaluation.metrics import SummarizationMetrics, tokens_to_text


class ModelBenchmark:
    """Benchmark model performance."""
    
    def __init__(self, model_path, model_type, data_dir, device='cpu'):
        """
        Initialize benchmark.
        
        Args:
            model_path: Path to model checkpoint
            model_type: Type of model ('mobilenet_lstm' or 'efficientnet_transformer')
            data_dir: Path to data directory
            device: Device to run on
        """
        self.device = torch.device(device)
        self.model_type = model_type
        
        # Load vocabulary
        vocab_path = Path(data_dir) / "vocabulary.pkl"
        self.vocab = load_vocabulary(vocab_path)
        
        # Load model - check if it's quantized
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        is_quantized = checkpoint.get('quantized', False)
        
        if is_quantized:
            print(f"Loading quantized model...")
            # For quantized models, we need to load the state dict directly
            if model_type == "mobilenet_lstm":
                self.model = MobileNetLSTMModel(
                    vocab_size=checkpoint['vocab_size'],
                    max_seq_length=checkpoint['max_seq_length']
                )
            elif model_type == "efficientnet_transformer":
                self.model = EfficientNetTransformerModel(
                    vocab_size=checkpoint['vocab_size'],
                    max_seq_length=checkpoint['max_seq_length']
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Load quantized state dict with strict=False to handle quantized layers
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            self.model.to(device)
        else:
            # Regular model loading
            if model_type == "mobilenet_lstm":
                self.model, _ = MobileNetLSTMModel.load_checkpoint(model_path, device=device)
            elif model_type == "efficientnet_transformer":
                self.model, _ = EfficientNetTransformerModel.load_checkpoint(model_path, device=device)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
        
        self.model.eval()
        
        # Load test data
        dataloaders = create_dataloaders(data_dir, batch_size=1, num_workers=0)
        self.test_loader = dataloaders['test']
        
        # Metrics
        self.metrics_calculator = SummarizationMetrics()
    
    def measure_model_size(self):
        """Measure model size in MB."""
        size_mb = self.model.get_model_size_mb()
        return size_mb
    
    def measure_inference_time(self, num_samples=100):
        """
        Measure average inference time.
        
        Args:
            num_samples: Number of samples to test
        
        Returns:
            Average inference time in milliseconds
        """
        inference_times = []
        
        with torch.no_grad():
            for i, batch in enumerate(self.test_loader):
                if i >= num_samples:
                    break
                
                images = batch['image'].to(self.device)
                
                # Warm up (first inference may be slower)
                if i == 0:
                    _ = self.model.generate(images, max_length=50)
                    continue
                
                # Measure time
                start_time = time.perf_counter()
                _ = self.model.generate(images, max_length=50)
                end_time = time.perf_counter()
                
                inference_time_ms = (end_time - start_time) * 1000
                inference_times.append(inference_time_ms)
        
        avg_time = np.mean(inference_times)
        std_time = np.std(inference_times)
        
        return {
            'avg_ms': avg_time,
            'std_ms': std_time,
            'min_ms': np.min(inference_times),
            'max_ms': np.max(inference_times)
        }
    
    def measure_accuracy(self, num_samples=None):
        """
        Measure accuracy metrics on test set.
        
        Args:
            num_samples: Number of samples to evaluate (None for all)
        
        Returns:
            Dictionary with average metrics
        """
        all_references = []
        all_hypotheses = []
        
        with torch.no_grad():
            for i, batch in enumerate(tqdm(self.test_loader, desc="Evaluating")):
                if num_samples is not None and i >= num_samples:
                    break
                
                images = batch['image'].to(self.device)
                reference_text = batch['summary_text'][0]
                
                # Generate summary
                generated_tokens = self.model.generate(images, max_length=50)
                hypothesis_text = tokens_to_text(generated_tokens[0], self.vocab['idx2word'])
                
                all_references.append(reference_text)
                all_hypotheses.append(hypothesis_text)
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_batch_metrics(all_references, all_hypotheses)
        
        return metrics
    
    def run_full_benchmark(self, num_inference_samples=100, num_accuracy_samples=None):
        """
        Run full benchmark.
        
        Args:
            num_inference_samples: Number of samples for inference time measurement
            num_accuracy_samples: Number of samples for accuracy measurement
        
        Returns:
            Dictionary with all benchmark results
        """
        print("\n" + "=" * 60)
        print(f"Benchmarking {self.model_type}")
        print("=" * 60)
        
        # Model size
        print("\n📏 Measuring model size...")
        size_mb = self.measure_model_size()
        print(f"Model size: {size_mb:.2f} MB")
        
        # Inference time
        print(f"\n⏱️  Measuring inference time ({num_inference_samples} samples)...")
        inference_times = self.measure_inference_time(num_inference_samples)
        print(f"Average inference time: {inference_times['avg_ms']:.2f} ± {inference_times['std_ms']:.2f} ms")
        print(f"Min: {inference_times['min_ms']:.2f} ms, Max: {inference_times['max_ms']:.2f} ms")
        
        # Accuracy
        print(f"\n📊 Measuring accuracy...")
        accuracy_metrics = self.measure_accuracy(num_accuracy_samples)
        print("Metrics:")
        for metric, value in accuracy_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Check KPIs
        print("\n✅ KPI Check:")
        print(f"  Model size < 2MB: {'✓' if size_mb < 2.0 else '✗'} ({size_mb:.2f} MB)")
        print(f"  Inference time < 50ms: {'✓' if inference_times['avg_ms'] < 50 else '✗'} ({inference_times['avg_ms']:.2f} ms)")
        print(f"  Accuracy > 90%: {'✓' if accuracy_metrics.get('accuracy', 0) > 0.9 else '✗'} ({accuracy_metrics.get('accuracy', 0)*100:.2f}%)")
        
        results = {
            'model_type': self.model_type,
            'model_size_mb': size_mb,
            'inference_time': inference_times,
            'accuracy_metrics': accuracy_metrics,
            'kpis': {
                'size_ok': bool(size_mb < 2.0),
                'speed_ok': bool(inference_times['avg_ms'] < 50),
                'accuracy_ok': bool(accuracy_metrics.get('accuracy', 0) > 0.9)
            }
        }
        
        return results


def main():
    """Main benchmark function."""
    parser = argparse.ArgumentParser(description="Benchmark screen summarization model")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--model_type", type=str, required=True,
                       choices=["mobilenet_lstm", "efficientnet_transformer"],
                       help="Type of model")
    parser.add_argument("--data_dir", type=str, default="datasets/processed",
                       help="Path to processed data directory")
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="Device to run on")
    parser.add_argument("--num_inference_samples", type=int, default=100,
                       help="Number of samples for inference time measurement")
    parser.add_argument("--num_accuracy_samples", type=int, default=None,
                       help="Number of samples for accuracy measurement (None for all)")
    parser.add_argument("--output", type=str, default=None,
                       help="Output JSON file for results")
    
    args = parser.parse_args()
    
    # Run benchmark
    benchmark = ModelBenchmark(
        model_path=args.model_path,
        model_type=args.model_type,
        data_dir=args.data_dir,
        device=args.device
    )
    
    results = benchmark.run_full_benchmark(
        num_inference_samples=args.num_inference_samples,
        num_accuracy_samples=args.num_accuracy_samples
    )
    
    # Save results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to {args.output}")
    
    print("\n" + "=" * 60)
    print("✅ Benchmark complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
