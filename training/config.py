"""
Training configuration and hyperparameters.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Model selection
    model_name: str = "mobilenet_lstm"  # or "efficientnet_transformer"
    
    # Data
    data_dir: Path = Path("datasets/processed")
    batch_size: int = 32
    num_workers: int = 4
    
    # Model hyperparameters
    vocab_size: int = 5000  # Will be loaded from vocabulary
    max_seq_length: int = 50
    embed_dim: int = 256
    hidden_dim: int = 512
    dropout: float = 0.3
    
    # Training
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip: float = 5.0
    
    # Learning rate scheduling
    lr_scheduler: str = "cosine"  # "cosine" or "step"
    warmup_epochs: int = 5
    
    # Early stopping
    patience: int = 10
    min_delta: float = 0.001
    
    # Checkpointing
    checkpoint_dir: Path = Path("checkpoints")
    save_every_n_epochs: int = 5
    
    # Logging
    log_every_n_steps: int = 100
    
    # Device
    device: str = "cuda"  # "cuda" or "cpu"
    
    # Mixed precision training
    use_amp: bool = True
    
    # Test mode (for quick testing)
    test_mode: bool = False
    test_samples: int = 100


# Model-specific configurations
MOBILENET_LSTM_CONFIG = TrainingConfig(
    model_name="mobilenet_lstm",
    embed_dim=256,
    hidden_dim=512,
    dropout=0.3,
    learning_rate=1e-4,
)

EFFICIENTNET_TRANSFORMER_CONFIG = TrainingConfig(
    model_name="efficientnet_transformer",
    embed_dim=256,
    hidden_dim=512,
    dropout=0.1,
    learning_rate=5e-5,
)
