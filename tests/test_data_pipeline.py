"""
Unit tests for data pipeline.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from data.dataset import Screen2WordsDataset, create_dataloaders


def test_dataset_loading():
    """Test dataset can be loaded."""
    # This test requires preprocessed data
    # Skip if data not available
    data_path = Path("datasets/processed/train_data.pkl")
    if not data_path.exists():
        pytest.skip("Preprocessed data not available")
    
    dataset = Screen2WordsDataset(data_path, augment=False)
    assert len(dataset) > 0


def test_dataset_getitem():
    """Test dataset __getitem__ returns correct format."""
    data_path = Path("datasets/processed/train_data.pkl")
    if not data_path.exists():
        pytest.skip("Preprocessed data not available")
    
    dataset = Screen2WordsDataset(data_path, augment=False)
    sample = dataset[0]
    
    assert 'image' in sample
    assert 'summary_tokens' in sample
    assert 'summary_text' in sample
    assert 'screen_id' in sample
    
    assert sample['image'].shape == (3, 224, 224)
    assert sample['summary_tokens'].dtype == torch.long


def test_dataloader_creation():
    """Test dataloader creation."""
    data_dir = Path("datasets/processed")
    if not (data_dir / "train_data.pkl").exists():
        pytest.skip("Preprocessed data not available")
    
    dataloaders = create_dataloaders(data_dir, batch_size=4, num_workers=0)
    
    assert 'train' in dataloaders
    assert 'dev' in dataloaders
    assert 'test' in dataloaders


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
