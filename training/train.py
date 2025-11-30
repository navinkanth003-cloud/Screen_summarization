"""
Main training script for screen summarization models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
import json
import pickle
from tqdm import tqdm
import argparse
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.mobilenet_lstm import MobileNetLSTMModel
from models.efficientnet_transformer import EfficientNetTransformerModel
from data.dataset import create_dataloaders, load_vocabulary
from training.config import TrainingConfig, MOBILENET_LSTM_CONFIG, EFFICIENTNET_TRANSFORMER_CONFIG


class Trainer:
    """Trainer for screen summarization models."""
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Create checkpoint directory
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Load vocabulary
        vocab_path = config.data_dir / "vocabulary.pkl"
        self.vocab = load_vocabulary(vocab_path)
        config.vocab_size = self.vocab['vocab_size']
        print(f"Vocabulary size: {config.vocab_size}")
        
        # Create model
        self.model = self._create_model()
        self.model.to(self.device)
        print(f"Model parameters: {self.model.count_parameters():,}")
        print(f"Model size: {self.model.get_model_size_mb():.2f} MB")
        
        # Create dataloaders
        self.dataloaders = create_dataloaders(
            config.data_dir,
            batch_size=config.batch_size,
            num_workers=config.num_workers
        )
        
        # Loss function (ignore padding token)
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision scaler
        self.scaler = GradScaler() if config.use_amp else None
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
    
    def _create_model(self):
        """Create model based on config."""
        if self.config.model_name == "mobilenet_lstm":
            return MobileNetLSTMModel(
                vocab_size=self.config.vocab_size,
                max_seq_length=self.config.max_seq_length,
                embed_dim=self.config.embed_dim,
                hidden_dim=self.config.hidden_dim,
                dropout=self.config.dropout
            )
        elif self.config.model_name == "efficientnet_transformer":
            return EfficientNetTransformerModel(
                vocab_size=self.config.vocab_size,
                max_seq_length=self.config.max_seq_length,
                embed_dim=self.config.embed_dim,
                dropout=self.config.dropout
            )
        else:
            raise ValueError(f"Unknown model: {self.config.model_name}")
    
    def _create_scheduler(self):
        """Create learning rate scheduler."""
        if self.config.lr_scheduler == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.num_epochs,
                eta_min=1e-6
            )
        elif self.config.lr_scheduler == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=10,
                gamma=0.5
            )
        else:
            return None
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.dataloaders['train'], desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            target_sequences = batch['summary_tokens'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.config.use_amp:
                with autocast():
                    predictions = self.model(images, target_sequences)
                    
                    # Reshape for loss calculation
                    predictions = predictions.view(-1, self.config.vocab_size)
                    targets = target_sequences.view(-1)
                    
                    loss = self.criterion(predictions, targets)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(images, target_sequences)
                
                # Reshape for loss calculation
                predictions = predictions.view(-1, self.config.vocab_size)
                targets = target_sequences.view(-1)
                
                loss = self.criterion(predictions, targets)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                
                # Optimizer step
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Log
            if (batch_idx + 1) % self.config.log_every_n_steps == 0:
                avg_loss = total_loss / num_batches
                print(f"\nStep {batch_idx + 1}: Loss = {avg_loss:.4f}")
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self):
        """Validate model."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.dataloaders['dev'], desc="Validation"):
                images = batch['image'].to(self.device)
                target_sequences = batch['summary_tokens'].to(self.device)
                
                # Forward pass
                predictions = self.model(images, target_sequences)
                
                # Reshape for loss calculation
                predictions = predictions.view(-1, self.config.vocab_size)
                targets = target_sequences.view(-1)
                
                loss = self.criterion(predictions, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint."""
        checkpoint_path = self.config.checkpoint_dir / f"{self.config.model_name}_epoch_{self.current_epoch + 1}.pt"
        
        self.model.save_checkpoint(
            checkpoint_path,
            optimizer=self.optimizer,
            epoch=self.current_epoch,
            metrics={
                'train_loss': self.train_losses[-1] if self.train_losses else None,
                'val_loss': self.val_losses[-1] if self.val_losses else None,
                'best_val_loss': self.best_val_loss
            }
        )
        
        print(f"Checkpoint saved: {checkpoint_path}")
        
        # Save best model
        if is_best:
            best_path = self.config.checkpoint_dir / f"{self.config.model_name}_best.pt"
            self.model.save_checkpoint(
                best_path,
                optimizer=self.optimizer,
                epoch=self.current_epoch,
                metrics={
                    'train_loss': self.train_losses[-1],
                    'val_loss': self.val_losses[-1],
                    'best_val_loss': self.best_val_loss
                }
            )
            print(f"Best model saved: {best_path}")
    
    def train(self):
        """Main training loop."""
        print("\n" + "=" * 60)
        print(f"Training {self.config.model_name}")
        print("=" * 60)
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate()
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Print epoch summary
            print(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Check for improvement
            is_best = val_loss < self.best_val_loss - self.config.min_delta
            
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(is_best=True)
            else:
                self.patience_counter += 1
            
            # Save checkpoint periodically
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(is_best=False)
            
            # Early stopping
            if self.patience_counter >= self.config.patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        # Save training history
        history_path = self.config.checkpoint_dir / f"{self.config.model_name}_history.json"
        with open(history_path, 'w') as f:
            json.dump({
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'best_val_loss': self.best_val_loss,
                'num_epochs': self.current_epoch + 1
            }, f, indent=2)
        
        print("\n" + "=" * 60)
        print("Training complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("=" * 60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train screen summarization model")
    parser.add_argument("--model", type=str, default="mobilenet_lstm",
                       choices=["mobilenet_lstm", "efficientnet_transformer"],
                       help="Model to train")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Number of epochs (overrides config)")
    parser.add_argument("--batch_size", type=int, default=None,
                       help="Batch size (overrides config)")
    parser.add_argument("--test_mode", action="store_true",
                       help="Run in test mode with minimal data")
    
    args = parser.parse_args()
    
    # Select configuration
    if args.model == "mobilenet_lstm":
        config = MOBILENET_LSTM_CONFIG
    else:
        config = EFFICIENTNET_TRANSFORMER_CONFIG
    
    # Override config with command line arguments
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.test_mode:
        config.test_mode = True
        config.num_epochs = 2
    
    # Create trainer and train
    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
