"""
Create a minimal test dataset from existing Rico images.
This creates a small working dataset so you can test the pipeline.
"""

import os
import pandas as pd
import random
from pathlib import Path

def create_minimal_dataset():
    """Create minimal dataset from existing Rico images."""
    
    project_root = Path(__file__).parent.parent
    rico_dir = project_root / "datasets" / "rico" / "combined"
    output_dir = project_root / "datasets" / "screen2words"
    
    print("=" * 60)
    print("Creating Minimal Test Dataset")
    print("=" * 60)
    
    # Get all available Rico images
    if not rico_dir.exists():
        print(f"Error: Rico directory not found: {rico_dir}")
        return
    
    jpg_files = list(rico_dir.glob("*.jpg"))
    print(f"\nFound {len(jpg_files)} Rico images")
    
    if len(jpg_files) == 0:
        print("Error: No images found!")
        return
    
    # Sample images for train/dev/test
    num_samples = min(300, len(jpg_files))  # Use 300 samples total
    sampled_files = random.sample(jpg_files, num_samples)
    
    # Extract screen IDs (filename without extension)
    screen_ids = [f.stem for f in sampled_files]
    
    # Create splits (70/15/15)
    train_size = int(num_samples * 0.7)
    dev_size = int(num_samples * 0.15)
    
    train_ids = screen_ids[:train_size]
    dev_ids = screen_ids[train_size:train_size + dev_size]
    test_ids = screen_ids[train_size + dev_size:]
    
    print(f"\nCreating splits:")
    print(f"  Train: {len(train_ids)} samples")
    print(f"  Dev: {len(dev_ids)} samples")
    print(f"  Test: {len(test_ids)} samples")
    
    # Create output directory
    split_dir = output_dir / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    
    # Save split files
    with open(split_dir / "train.csv", 'w') as f:
        f.write("screenId\n")
        for sid in train_ids:
            f.write(f"{sid}\n")
    
    with open(split_dir / "dev.csv", 'w') as f:
        f.write("screenId\n")
        for sid in dev_ids:
            f.write(f"{sid}\n")
    
    with open(split_dir / "test.csv", 'w') as f:
        f.write("screenId\n")
        for sid in test_ids:
            f.write(f"{sid}\n")
    
    print(f"\n[OK] Split files created in {split_dir}")
    
    # Create dummy summaries (since we don't have real ones)
    print("\nCreating dummy summaries...")
    summaries = []
    for sid in screen_ids:
        # Create a simple dummy summary
        summary = f"mobile app screen showing user interface elements"
        summaries.append({'screenId': sid, 'summary': summary})
    
    df = pd.DataFrame(summaries)
    summary_file = output_dir / "screen_summaries.csv"
    df.to_csv(summary_file, index=False)
    
    print(f"[OK] Summaries file created: {summary_file}")
    
    print("\n" + "=" * 60)
    print("[OK] Minimal dataset created successfully!")
    print("=" * 60)
    print(f"\nDataset location: {output_dir}")
    print("\nNext step:")
    print("  python data/preprocess.py")


if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    create_minimal_dataset()
