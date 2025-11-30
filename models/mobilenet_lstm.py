"""
Model 1: MobileNetV3-Small + LSTM Encoder-Decoder

This model uses:
- MobileNetV3-Small as image encoder (pretrained on ImageNet)
- LSTM decoder with attention mechanism
- Designed for <2MB after quantization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from .base_model import BaseScreenSummarizationModel


class AttentionModule(nn.Module):
    """Bahdanau attention mechanism."""
    
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
    
    def forward(self, encoder_out, decoder_hidden):
        """
        Args:
            encoder_out: [batch_size, num_pixels, encoder_dim]
            decoder_hidden: [batch_size, decoder_dim]
        
        Returns:
            attention_weights: [batch_size, num_pixels]
            context: [batch_size, encoder_dim]
        """
        att1 = self.encoder_att(encoder_out)  # [batch_size, num_pixels, attention_dim]
        att2 = self.decoder_att(decoder_hidden)  # [batch_size, attention_dim]
        att = self.full_att(torch.tanh(att1 + att2.unsqueeze(1))).squeeze(2)  # [batch_size, num_pixels]
        
        attention_weights = F.softmax(att, dim=1)
        context = (encoder_out * attention_weights.unsqueeze(2)).sum(dim=1)  # [batch_size, encoder_dim]
        
        return attention_weights, context


class MobileNetLSTMModel(BaseScreenSummarizationModel):
    """MobileNetV3-Small + LSTM with Attention."""
    
    def __init__(self, vocab_size, max_seq_length, embed_dim=256, hidden_dim=512, 
                 encoder_dim=576, attention_dim=256, dropout=0.3):
        """
        Initialize model.
        
        Args:
            vocab_size: Vocabulary size
            max_seq_length: Maximum sequence length
            embed_dim: Embedding dimension
            hidden_dim: LSTM hidden dimension
            encoder_dim: Encoder output dimension (MobileNetV3-Small outputs 576)
            attention_dim: Attention dimension
            dropout: Dropout rate
        """
        super().__init__(vocab_size, max_seq_length)
        
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.encoder_dim = encoder_dim
        
        # Image encoder: MobileNetV3-Small
        mobilenet = models.mobilenet_v3_small(pretrained=True)
        # Remove classifier, keep features
        self.encoder = nn.Sequential(*list(mobilenet.features.children()))
        
        # Adaptive pooling to get fixed spatial size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))  # 7x7 = 49 pixels
        
        # Embedding layer for words
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Attention module
        self.attention = AttentionModule(encoder_dim, hidden_dim, attention_dim)
        
        # LSTM decoder
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, hidden_dim)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize hidden state
        self.init_h = nn.Linear(encoder_dim, hidden_dim)
        self.init_c = nn.Linear(encoder_dim, hidden_dim)
    
    def encode_images(self, images):
        """
        Encode images to feature maps.
        
        Args:
            images: [batch_size, 3, 224, 224]
        
        Returns:
            encoder_out: [batch_size, num_pixels, encoder_dim]
        """
        features = self.encoder(images)  # [batch_size, 576, 7, 7]
        features = self.adaptive_pool(features)  # [batch_size, 576, 7, 7]
        
        batch_size = features.size(0)
        encoder_dim = features.size(1)
        
        # Reshape to [batch_size, num_pixels, encoder_dim]
        encoder_out = features.permute(0, 2, 3, 1)  # [batch_size, 7, 7, 576]
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)  # [batch_size, 49, 576]
        
        return encoder_out
    
    def init_hidden_state(self, encoder_out):
        """Initialize LSTM hidden state from encoder output."""
        mean_encoder_out = encoder_out.mean(dim=1)  # [batch_size, encoder_dim]
        h = self.init_h(mean_encoder_out)  # [batch_size, hidden_dim]
        c = self.init_c(mean_encoder_out)  # [batch_size, hidden_dim]
        return h, c
    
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
        
        # Encode images
        encoder_out = self.encode_images(images)  # [batch_size, num_pixels, encoder_dim]
        
        # Initialize hidden state
        h, c = self.init_hidden_state(encoder_out)
        
        # Prepare for decoding
        seq_len = target_sequences.size(1) if target_sequences is not None else self.max_seq_length
        predictions = torch.zeros(batch_size, seq_len, self.vocab_size).to(images.device)
        
        # Start with <START> token (index 1)
        input_token = torch.ones(batch_size, dtype=torch.long).to(images.device)
        
        for t in range(seq_len):
            # Embed current token
            embeddings = self.embedding(input_token)  # [batch_size, embed_dim]
            
            # Attention
            attention_weights, context = self.attention(encoder_out, h)
            
            # LSTM step
            lstm_input = torch.cat([embeddings, context], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            
            # Predict next token
            output = self.fc(self.dropout(h))  # [batch_size, vocab_size]
            predictions[:, t, :] = output
            
            # Teacher forcing: use target if available, else use prediction
            if target_sequences is not None and t < seq_len - 1:
                input_token = target_sequences[:, t + 1]
            else:
                input_token = output.argmax(dim=1)
        
        return predictions
    
    def generate(self, images, max_length=None, temperature=1.0):
        """
        Generate summaries from images.
        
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
        
        # Initialize hidden state
        h, c = self.init_hidden_state(encoder_out)
        
        # Start with <START> token
        input_token = torch.ones(batch_size, dtype=torch.long).to(device)
        
        generated_sequences = []
        
        for t in range(max_length):
            # Embed current token
            embeddings = self.embedding(input_token)
            
            # Attention
            attention_weights, context = self.attention(encoder_out, h)
            
            # LSTM step
            lstm_input = torch.cat([embeddings, context], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            
            # Predict next token
            output = self.fc(h)  # [batch_size, vocab_size]
            
            # Sample from distribution
            probs = F.softmax(output / temperature, dim=1)
            input_token = torch.multinomial(probs, 1).squeeze(1)
            
            generated_sequences.append(input_token.unsqueeze(1))
            
            # Stop if all sequences generated <END> token (index 2)
            if (input_token == 2).all():
                break
        
        generated_sequences = torch.cat(generated_sequences, dim=1)
        return generated_sequences


if __name__ == "__main__":
    # Test model
    print("Testing MobileNetV3-LSTM Model...")
    
    model = MobileNetLSTMModel(vocab_size=5000, max_seq_length=50)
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
    
    print("\n✅ Model test complete!")
