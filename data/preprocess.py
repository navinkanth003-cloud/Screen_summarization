"""
Preprocess Screen2Words dataset and Rico screenshots.

This script:
1. Loads Screen2Words summaries
2. Matches summaries with Rico screenshots
3. Resizes and normalizes images
4. Tokenizes summaries
5. Creates train/val/test splits
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import json
import pickle
from collections import Counter


class Screen2WordsPreprocessor:
    """Preprocessor for Screen2Words dataset."""
    
    def __init__(self, data_dir, output_dir, img_size=224, max_seq_length=50):
        """
        Initialize preprocessor.
        
        Args:
            data_dir: Path to datasets directory
            output_dir: Path to save processed data
            img_size: Target image size (default: 224 for MobileNet/EfficientNet)
            max_seq_length: Maximum summary length in tokens
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.img_size = img_size
        self.max_seq_length = max_seq_length
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Vocabulary
        self.word2idx = {"<PAD>": 0, "<START>": 1, "<END>": 2, "<UNK>": 3}
        self.idx2word = {0: "<PAD>", 1: "<START>", 2: "<END>", 3: "<UNK>"}
        self.vocab_size = 4
    
    def load_summaries(self):
        """Load Screen2Words summaries."""
        print("📄 Loading summaries...")
        
        summaries_path = self.data_dir / "screen2words" / "screen_summaries.csv"
        df = pd.read_csv(summaries_path)
        
        print(f"✓ Loaded {len(df)} summaries")
        return df
    
    def load_splits(self):
        """Load train/dev/test splits."""
        print("📊 Loading data splits...")
        
        splits = {}
        for split in ['train', 'dev', 'test']:
            path = self.data_dir / "screen2words" / "split" / f"{split}.csv"
            try:
                # Read CSV - split files may not have headers, just screen IDs
                df = pd.read_csv(path, on_bad_lines='skip', engine='python')
                
                # Check if it has the right columns
                if 'screenId' not in df.columns:
                    # If no header or wrong columns, assume first column is screenId
                    df.columns = ['screenId'] if len(df.columns) == 1 else ['screenId'] + [f'col_{i}' for i in range(1, len(df.columns))]
                
                splits[split] = df
                print(f"✓ {split}: {len(splits[split])} samples")
            except Exception as e:
                print(f"✗ Error loading {split}: {e}")
                # Try reading as single column with no header
                try:
                    splits[split] = pd.read_csv(path, header=None, names=['screenId'])
                    print(f"✓ {split} (no header): {len(splits[split])} samples")
                except Exception as e2:
                    print(f"✗ Fallback also failed: {e2}")
                    raise
        
        return splits
    
    def build_vocabulary(self, summaries, min_freq=2):
        """Build vocabulary from summaries."""
        print("📚 Building vocabulary...")
        
        # Tokenize and count words
        word_counts = Counter()
        for summary in tqdm(summaries, desc="Tokenizing"):
            tokens = summary.lower().split()
            word_counts.update(tokens)
        
        # Add words above minimum frequency
        for word, count in word_counts.items():
            if count >= min_freq:
                self.word2idx[word] = self.vocab_size
                self.idx2word[self.vocab_size] = word
                self.vocab_size += 1
        
        print(f"✓ Vocabulary size: {self.vocab_size}")
        
        # Save vocabulary
        vocab_path = self.output_dir / "vocabulary.pkl"
        with open(vocab_path, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'vocab_size': self.vocab_size
            }, f)
        print(f"✓ Vocabulary saved to {vocab_path}")
    
    def tokenize_summary(self, summary):
        """Convert summary to token indices."""
        tokens = summary.lower().split()
        indices = [self.word2idx.get(token, self.word2idx["<UNK>"]) for token in tokens]
        
        # Add START and END tokens
        indices = [self.word2idx["<START>"]] + indices + [self.word2idx["<END>"]]
        
        # Pad or truncate
        if len(indices) < self.max_seq_length:
            indices += [self.word2idx["<PAD>"]] * (self.max_seq_length - len(indices))
        else:
            indices = indices[:self.max_seq_length]
        
        return np.array(indices, dtype=np.int32)
    
    def preprocess_image(self, image_path):
        """Preprocess image: resize and normalize."""
        try:
            # Load image
            img = Image.open(image_path).convert('RGB')
            
            # Resize
            img = img.resize((self.img_size, self.img_size), Image.LANCZOS)
            
            # Convert to numpy array and normalize to [0, 1]
            img_array = np.array(img, dtype=np.float32) / 255.0
            
            return img_array
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def process_split(self, split_name, split_df, summaries_df):
        """Process a data split."""
        print(f"\n🔄 Processing {split_name} split...")
        
        processed_data = []
        skipped = 0
        
        for idx, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Processing {split_name}"):
            screen_id = row['screenId']
            
            # Find summary
            summary_row = summaries_df[summaries_df['screenId'] == screen_id]
            if summary_row.empty:
                skipped += 1
                continue
            
            summary = summary_row.iloc[0]['summary']
            
            # Find screenshot
            screenshot_path = self.data_dir / "rico" / "combined" / f"{screen_id}.jpg"
            if not screenshot_path.exists():
                skipped += 1
                continue
            
            # Preprocess image
            img_array = self.preprocess_image(screenshot_path)
            if img_array is None:
                skipped += 1
                continue
            
            # Tokenize summary
            summary_tokens = self.tokenize_summary(summary)
            
            processed_data.append({
                'screen_id': screen_id,
                'image': img_array,
                'summary': summary,
                'summary_tokens': summary_tokens
            })
        
        print(f"✓ Processed {len(processed_data)} samples ({skipped} skipped)")
        
        # Save processed data
        output_path = self.output_dir / f"{split_name}_data.pkl"
        with open(output_path, 'wb') as f:
            pickle.dump(processed_data, f)
        print(f"✓ Saved to {output_path}")
        
        return processed_data
    
    def create_metadata(self, train_data, dev_data, test_data):
        """Create metadata file."""
        metadata = {
            'img_size': self.img_size,
            'max_seq_length': self.max_seq_length,
            'vocab_size': self.vocab_size,
            'train_samples': len(train_data),
            'dev_samples': len(dev_data),
            'test_samples': len(test_data),
            'total_samples': len(train_data) + len(dev_data) + len(test_data)
        }
        
        metadata_path = self.output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ Metadata saved to {metadata_path}")
        print(f"\nDataset Statistics:")
        print(f"  Image size: {self.img_size}x{self.img_size}")
        print(f"  Max sequence length: {self.max_seq_length}")
        print(f"  Vocabulary size: {self.vocab_size}")
        print(f"  Train samples: {len(train_data)}")
        print(f"  Dev samples: {len(dev_data)}")
        print(f"  Test samples: {len(test_data)}")
        print(f"  Total samples: {metadata['total_samples']}")
    
    def run(self):
        """Run full preprocessing pipeline."""
        print("=" * 60)
        print("Screen2Words Preprocessing Pipeline")
        print("=" * 60)
        
        # Load data
        summaries_df = self.load_summaries()
        splits = self.load_splits()
        
        # Build vocabulary from training summaries
        train_summaries = summaries_df[summaries_df['screenId'].isin(splits['train']['screenId'])]['summary']
        self.build_vocabulary(train_summaries)
        
        # Process each split
        train_data = self.process_split('train', splits['train'], summaries_df)
        dev_data = self.process_split('dev', splits['dev'], summaries_df)
        test_data = self.process_split('test', splits['test'], summaries_df)
        
        # Create metadata
        self.create_metadata(train_data, dev_data, test_data)
        
        print("\n" + "=" * 60)
        print("✅ Preprocessing complete!")
        print("=" * 60)
        print(f"\nProcessed data saved to: {self.output_dir}")


def main():
    """Main preprocessing function."""
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "datasets"
    output_dir = project_root / "datasets" / "processed"
    
    preprocessor = Screen2WordsPreprocessor(
        data_dir=data_dir,
        output_dir=output_dir,
        img_size=224,
        max_seq_length=50
    )
    
    preprocessor.run()


if __name__ == "__main__":
    main()
