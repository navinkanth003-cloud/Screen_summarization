"""
Abstract base class for screen summarization models.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseScreenSummarizationModel(nn.Module, ABC):
    """Abstract base class for screen summarization models."""
    
    def __init__(self, vocab_size, max_seq_length):
        """
        Initialize base model.
        
        Args:
            vocab_size: Size of vocabulary
            max_seq_length: Maximum sequence length
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
    
    @abstractmethod
    def forward(self, images, target_sequences=None):
        """
        Forward pass.
        
        Args:
            images: Batch of images [batch_size, 3, H, W]
            target_sequences: Target sequences for training [batch_size, seq_len]
        
        Returns:
            logits: Predicted logits [batch_size, seq_len, vocab_size]
        """
        pass
    
    @abstractmethod
    def generate(self, images, max_length=None, temperature=1.0):
        """
        Generate summaries from images.
        
        Args:
            images: Batch of images [batch_size, 3, H, W]
            max_length: Maximum generation length
            temperature: Sampling temperature
        
        Returns:
            generated_sequences: Generated token sequences [batch_size, seq_len]
        """
        pass
    
    def count_parameters(self):
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size_mb(self):
        """Get model size in MB."""
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb
    
    def save_checkpoint(self, path, optimizer=None, epoch=None, metrics=None):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'vocab_size': self.vocab_size,
            'max_seq_length': self.max_seq_length,
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        if epoch is not None:
            checkpoint['epoch'] = epoch
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        torch.save(checkpoint, path)
    
    @classmethod
    def load_checkpoint(cls, path, device='cpu'):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        
        model = cls(
            vocab_size=checkpoint['vocab_size'],
            max_seq_length=checkpoint['max_seq_length']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        
        return model, checkpoint
