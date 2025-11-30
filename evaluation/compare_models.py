"""
Compare multiple models and generate evaluation report.
"""

import json
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def load_benchmark_results(results_paths):
    """Load benchmark results from JSON files."""
    results = []
    for path in results_paths:
        with open(path, 'r') as f:
            results.append(json.load(f))
    return results


def create_comparison_table(results):
    """Create comparison table."""
    data = []
    
    for result in results:
        row = {
            'Model': result['model_type'],
            'Size (MB)': f"{result['model_size_mb']:.2f}",
            'Inference Time (ms)': f"{result['inference_time']['avg_ms']:.2f}",
            'BLEU': f"{result['accuracy_metrics']['bleu']:.4f}",
            'ROUGE-L': f"{result['accuracy_metrics']['rougeL']:.4f}",
            'METEOR': f"{result['accuracy_metrics']['meteor']:.4f}",
            'Accuracy': f"{result['accuracy_metrics']['accuracy']*100:.2f}%",
            'Size OK': '✓' if result['kpis']['size_ok'] else '✗',
            'Speed OK': '✓' if result['kpis']['speed_ok'] else '✗',
            'Accuracy OK': '✓' if result['kpis']['accuracy_ok'] else '✗'
        }
        data.append(row)
    
    return pd.DataFrame(data)


def generate_markdown_report(results, output_path):
    """Generate markdown comparison report."""
    report = []
    
    report.append("# Model Comparison Report")
    report.append("")
    report.append("## Overview")
    report.append("")
    report.append("This report compares two screen summarization models:")
    report.append("1. **MobileNetV3 + LSTM**: Lightweight CNN with LSTM decoder and attention")
    report.append("2. **EfficientNet + Transformer**: Modern architecture with transformer decoder")
    report.append("")
    
    # KPI Requirements
    report.append("## KPI Requirements")
    report.append("")
    report.append("- **Model Size**: < 2MB")
    report.append("- **Inference Time**: < 50ms")
    report.append("- **Accuracy**: > 90%")
    report.append("")
    
    # Comparison Table
    report.append("## Performance Comparison")
    report.append("")
    
    df = create_comparison_table(results)
    report.append(df.to_markdown(index=False))
    report.append("")
    
    # Detailed Metrics
    report.append("## Detailed Metrics")
    report.append("")
    
    for result in results:
        model_name = result['model_type'].replace('_', ' ').title()
        report.append(f"### {model_name}")
        report.append("")
        
        # Model Size
        report.append(f"**Model Size**: {result['model_size_mb']:.2f} MB")
        kpi_status = "✅ Meets KPI" if result['kpis']['size_ok'] else "❌ Exceeds KPI"
        report.append(f"- {kpi_status}")
        report.append("")
        
        # Inference Time
        inf_time = result['inference_time']
        report.append(f"**Inference Time**:")
        report.append(f"- Average: {inf_time['avg_ms']:.2f} ms")
        report.append(f"- Std Dev: {inf_time['std_ms']:.2f} ms")
        report.append(f"- Min: {inf_time['min_ms']:.2f} ms")
        report.append(f"- Max: {inf_time['max_ms']:.2f} ms")
        kpi_status = "✅ Meets KPI" if result['kpis']['speed_ok'] else "❌ Exceeds KPI"
        report.append(f"- {kpi_status}")
        report.append("")
        
        # Accuracy Metrics
        metrics = result['accuracy_metrics']
        report.append(f"**Accuracy Metrics**:")
        report.append(f"- BLEU: {metrics['bleu']:.4f}")
        report.append(f"- ROUGE-1: {metrics['rouge1']:.4f}")
        report.append(f"- ROUGE-2: {metrics['rouge2']:.4f}")
        report.append(f"- ROUGE-L: {metrics['rougeL']:.4f}")
        report.append(f"- METEOR: {metrics['meteor']:.4f}")
        report.append(f"- Exact Match: {metrics['accuracy']*100:.2f}%")
        kpi_status = "✅ Meets KPI" if result['kpis']['accuracy_ok'] else "❌ Below KPI"
        report.append(f"- {kpi_status}")
        report.append("")
    
    # Recommendations
    report.append("## Recommendations")
    report.append("")
    
    # Find best model for each metric
    best_size = min(results, key=lambda x: x['model_size_mb'])
    best_speed = min(results, key=lambda x: x['inference_time']['avg_ms'])
    best_accuracy = max(results, key=lambda x: x['accuracy_metrics']['bleu'])
    
    report.append(f"- **Smallest Model**: {best_size['model_type']} ({best_size['model_size_mb']:.2f} MB)")
    report.append(f"- **Fastest Inference**: {best_speed['model_type']} ({best_speed['inference_time']['avg_ms']:.2f} ms)")
    report.append(f"- **Highest Accuracy**: {best_accuracy['model_type']} (BLEU: {best_accuracy['accuracy_metrics']['bleu']:.4f})")
    report.append("")
    
    # Overall recommendation
    all_kpis_met = [r for r in results if all(r['kpis'].values())]
    if all_kpis_met:
        best_overall = max(all_kpis_met, key=lambda x: x['accuracy_metrics']['bleu'])
        report.append(f"**Overall Recommendation**: {best_overall['model_type']}")
        report.append(f"- Meets all KPI requirements")
        report.append(f"- Best balance of size, speed, and accuracy")
    else:
        report.append("**Overall Recommendation**: None of the models meet all KPI requirements")
        report.append("- Consider further optimization or architecture adjustments")
    
    report.append("")
    
    # Write report
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"✅ Report saved to {output_path}")


def main():
    """Main comparison function."""
    parser = argparse.ArgumentParser(description="Compare screen summarization models")
    parser.add_argument("--results", nargs='+', required=True,
                       help="Paths to benchmark result JSON files")
    parser.add_argument("--output", type=str, default="docs/evaluation_report.md",
                       help="Output path for comparison report")
    
    args = parser.parse_args()
    
    # Load results
    results = load_benchmark_results(args.results)
    
    # Generate report
    generate_markdown_report(results, args.output)
    
    print("\n✅ Comparison complete!")


if __name__ == "__main__":
    main()
