"""
Dataset classes for PyTorch and TensorFlow.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
from pathlib import Path


class Screen2WordsDataset(Dataset):
    """PyTorch dataset for Screen2Words."""
    
    def __init__(self, data_path, augment=False):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to preprocessed data pickle file
            augment: Whether to apply data augmentation
        """
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)
        
        self.augment = augment
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        # Get image and summary
        image = torch.FloatTensor(sample['image']).permute(2, 0, 1)  # HWC -> CHW
        summary_tokens = torch.LongTensor(sample['summary_tokens'])
        
        # Data augmentation (if enabled)
        if self.augment:
            # Random horizontal flip
            if torch.rand(1) > 0.5:
                image = torch.flip(image, dims=[2])
            
            # Random brightness adjustment
            if torch.rand(1) > 0.5:
                brightness_factor = 0.8 + torch.rand(1) * 0.4  # [0.8, 1.2]
                image = torch.clamp(image * brightness_factor, 0, 1)
        
        return {
            'image': image,
            'summary_tokens': summary_tokens,
            'summary_text': sample['summary'],
            'screen_id': sample['screen_id']
        }


def create_dataloaders(data_dir, batch_size=32, num_workers=4):
    """
    Create PyTorch dataloaders for train/dev/test splits.
    
    Args:
        data_dir: Path to processed data directory
        batch_size: Batch size
        num_workers: Number of worker processes
    
    Returns:
        Dictionary with train, dev, test dataloaders
    """
    data_dir = Path(data_dir)
    
    # Create datasets
    train_dataset = Screen2WordsDataset(
        data_dir / "train_data.pkl",
        augment=True
    )
    
    dev_dataset = Screen2WordsDataset(
        data_dir / "dev_data.pkl",
        augment=False
    )
    
    test_dataset = Screen2WordsDataset(
        data_dir / "test_data.pkl",
        augment=False
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'dev': dev_loader,
        'test': test_loader
    }


def load_vocabulary(vocab_path):
    """Load vocabulary from pickle file."""
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    return vocab


if __name__ == "__main__":
    # Test dataset loading
    from pathlib import Path
    
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "datasets" / "processed"
    
    print("Testing dataset loading...")
    
    # Load vocabulary
    vocab = load_vocabulary(data_dir / "vocabulary.pkl")
    print(f"Vocabulary size: {vocab['vocab_size']}")
    
    # Create dataloaders
    dataloaders = create_dataloaders(data_dir, batch_size=4, num_workers=0)
    
    # Test train loader
    print("\nTesting train dataloader...")
    for batch in dataloaders['train']:
        print(f"Batch image shape: {batch['image'].shape}")
        print(f"Batch summary tokens shape: {batch['summary_tokens'].shape}")
        print(f"Sample summary: {batch['summary_text'][0]}")
        break
    
    print("\n✅ Dataset loading test complete!")
