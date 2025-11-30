"""
Model 2: EfficientNet-Lite0 + Lightweight Transformer

This model uses:
- EfficientNet-Lite0 as image encoder
- 2-layer transformer decoder with reduced hidden dimensions
- Optimized for mobile deployment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .base_model import BaseScreenSummarizationModel


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model, max_len=100):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, d_model]
        """
        return x + self.pe[:, :x.size(1), :]


class EfficientNetTransformerModel(BaseScreenSummarizationModel):
    """EfficientNet-Lite0 + Lightweight Transformer."""
    
    def __init__(self, vocab_size, max_seq_length, embed_dim=256, num_heads=4, 
                 num_layers=2, dim_feedforward=512, dropout=0.1):
        """
        Initialize model.
        
        Args:
            vocab_size: Vocabulary size
            max_seq_length: Maximum sequence length
            embed_dim: Embedding dimension (must be divisible by num_heads)
            num_heads: Number of attention heads
            num_layers: Number of transformer decoder layers
            dim_feedforward: Feedforward dimension
            dropout: Dropout rate
        """
        super().__init__(vocab_size, max_seq_length)
        
        self.embed_dim = embed_dim
        
        # Image encoder: Use MobileNetV3 as EfficientNet-Lite proxy
        # (EfficientNet-Lite not in torchvision, using MobileNetV3 as lightweight alternative)
        from torchvision import models
        mobilenet = models.mobilenet_v3_small(pretrained=True)
        self.encoder = nn.Sequential(*list(mobilenet.features.children()))
        
        # Project encoder features to embed_dim
        self.encoder_projection = nn.Linear(576, embed_dim)  # MobileNetV3-Small outputs 576
        
        # Adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Word embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(embed_dim, max_seq_length)
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output layer
        self.fc = nn.Linear(embed_dim, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def encode_images(self, images):
        """
        Encode images to feature maps.
        
        Args:
            images: [batch_size, 3, 224, 224]
        
        Returns:
            encoder_out: [batch_size, num_pixels, embed_dim]
        """
        features = self.encoder(images)  # [batch_size, 576, H, W]
        features = self.adaptive_pool(features)  # [batch_size, 576, 7, 7]
        
        batch_size = features.size(0)
        
        # Reshape to [batch_size, num_pixels, 576]
        features = features.permute(0, 2, 3, 1).contiguous()
        features = features.view(batch_size, -1, 576)  # [batch_size, 49, 576]
        
        # Project to embed_dim
        encoder_out = self.encoder_projection(features)  # [batch_size, 49, embed_dim]
        
        return encoder_out
    
    def generate_square_subsequent_mask(self, sz):
        """Generate causal mask for transformer."""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask
    
    def forward(self, images, target_sequences=None):
        """
        Forward pass for training.
        
        Args:
            images: [batch_size, 3, 224, 224]
            target_sequences: [batch_size, seq_len]
        
        Returns:
            predictions: [batch_size, seq_len, vocab_size]
        """
        batch_size = images.size(0)
        device = images.device
        
        # Encode images
        encoder_out = self.encode_images(images)  # [batch_size, num_pixels, embed_dim]
        
        # Prepare target sequences
        if target_sequences is None:
            # Inference mode: start with <START> token
            seq_len = self.max_seq_length
            target_sequences = torch.ones(batch_size, 1, dtype=torch.long).to(device)
        else:
            seq_len = target_sequences.size(1)
        
        # Embed target sequences
        tgt_embeddings = self.embedding(target_sequences)  # [batch_size, seq_len, embed_dim]
        tgt_embeddings = self.pos_encoder(tgt_embeddings)
        tgt_embeddings = self.dropout(tgt_embeddings)
        
        # Create causal mask
        tgt_mask = self.generate_square_subsequent_mask(seq_len).to(device)
        
        # Transformer decoder
        decoder_out = self.transformer_decoder(
            tgt=tgt_embeddings,
            memory=encoder_out,
            tgt_mask=tgt_mask
        )  # [batch_size, seq_len, embed_dim]
        
        # Project to vocabulary
        predictions = self.fc(decoder_out)  # [batch_size, seq_len, vocab_size]
        
        return predictions
    
    def generate(self, images, max_length=None, temperature=1.0):
        """
        Generate summaries from images using greedy decoding.
        
        Args:
            images: [batch_size, 3, 224, 224]
            max_length: Maximum generation length
            temperature: Sampling temperature
        
        Returns:
            generated_sequences: [batch_size, seq_len]
        """
        if max_length is None:
            max_length = self.max_seq_length
        
        batch_size = images.size(0)
        device = images.device
        
        # Encode images
        encoder_out = self.encode_images(images)
        
        # Start with <START> token (index 1)
        generated = torch.ones(batch_size, 1, dtype=torch.long).to(device)
        
        for _ in range(max_length - 1):
            # Get predictions for current sequence
            predictions = self.forward(images, generated)  # [batch_size, current_len, vocab_size]
            
            # Get last token prediction
            next_token_logits = predictions[:, -1, :] / temperature  # [batch_size, vocab_size]
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)  # [batch_size, 1]
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop if all sequences generated <END> token (index 2)
            if (next_token == 2).all():
                break
        
        return generated
    
    def generate_beam_search(self, images, beam_width=5, max_length=None):
        """
        Generate summaries using beam search.
        
        Args:
            images: [batch_size, 3, 224, 224]
            beam_width: Beam width
            max_length: Maximum generation length
        
        Returns:
            generated_sequences: [batch_size, seq_len]
        """
        if max_length is None:
            max_length = self.max_seq_length
        
        batch_size = images.size(0)
        device = images.device
        
        # For simplicity, only support batch_size=1 for beam search
        assert batch_size == 1, "Beam search only supports batch_size=1"
        
        # Encode images
        encoder_out = self.encode_images(images)  # [1, num_pixels, embed_dim]
        
        # Initialize beams: (sequence, score)
        beams = [(torch.ones(1, 1, dtype=torch.long).to(device), 0.0)]
        
        for _ in range(max_length - 1):
            candidates = []
            
            for seq, score in beams:
                # Skip if sequence ended
                if seq[0, -1].item() == 2:  # <END> token
                    candidates.append((seq, score))
                    continue
                
                # Get predictions
                predictions = self.forward(images, seq)
                next_token_logits = predictions[0, -1, :]  # [vocab_size]
                
                # Get top-k tokens
                log_probs = F.log_softmax(next_token_logits, dim=-1)
                top_probs, top_indices = torch.topk(log_probs, beam_width)
                
                # Create new candidates
                for prob, idx in zip(top_probs, top_indices):
                    new_seq = torch.cat([seq, idx.unsqueeze(0).unsqueeze(0)], dim=1)
                    new_score = score + prob.item()
                    candidates.append((new_seq, new_score))
            
            # Select top beams
            beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]
            
            # Stop if all beams ended
            if all(seq[0, -1].item() == 2 for seq, _ in beams):
                break
        
        # Return best sequence
        best_seq, _ = beams[0]
        return best_seq


if __name__ == "__main__":
    # Test model
    print("Testing EfficientNet-Transformer Model...")
    
    model = EfficientNetTransformerModel(vocab_size=5000, max_seq_length=50)
    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size_mb():.2f} MB")
    
    # Test forward pass
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224)
    target_sequences = torch.randint(0, 5000, (batch_size, 50))
    
    predictions = model(images, target_sequences)
    print(f"Predictions shape: {predictions.shape}")
    
    # Test generation
    generated = model.generate(images, max_length=20)
    print(f"Generated shape: {generated.shape}")
    
    # Test beam search (batch_size=1)
    single_image = images[:1]
    generated_beam = model.generate_beam_search(single_image, beam_width=3, max_length=20)
    print(f"Beam search generated shape: {generated_beam.shape}")
    
    print("\n✅ Model test complete!")
