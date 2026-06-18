"""
Training configuration using Python dataclasses.
Loaded from YAML and validated here.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import yaml
import os


@dataclass
class LossConfig:
    l1_weight: float = 1.0
    ssim_weight: float = 0.5
    sam_weight: float = 0.3
    perceptual_weight: float = 0.1
    use_perceptual: bool = False


@dataclass
class TrainingConfig:
    # Data
    train_h5: str = "data/processed/splits/train.h5"
    val_h5: str = "data/processed/splits/val.h5"
    test_h5: str = "data/processed/splits/test.h5"

    # Model
    model_name: str = "cloud_mask_unet"
    in_channels: int = 3
    features: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    dropout: float = 0.2

    # Training
    batch_size: int = 8
    patch_size: int = 256
    num_epochs: int = 50
    learning_rate: float = 0.0002
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0

    # Scheduler
    scheduler: str = "cosine"
    warmup_epochs: int = 5

    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val_loss"

    # Checkpointing
    checkpoint_dir: str = "models/checkpoints/cloud_mask"
    save_every: int = 5

    # Loss
    loss: LossConfig = field(default_factory=LossConfig)

    # Logging
    use_wandb: bool = False
    log_every: int = 10
    viz_every: int = 100

    # Device
    device: str = "cpu"
    num_workers: int = 0


def load_training_config(yaml_path: Optional[str] = None) -> TrainingConfig:
    """Load config from YAML, fall back to defaults."""
    config = TrainingConfig()

    if yaml_path and os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)

        training = data.get("training", {})
        model = data.get("model", {})

        # Update from yaml
        if "batch_size" in training:
            config.batch_size = training["batch_size"]
        if "num_epochs" in training:
            config.num_epochs = training["num_epochs"]
        if "learning_rate" in training:
            config.learning_rate = training["learning_rate"]
        if "weight_decay" in training:
            config.weight_decay = training["weight_decay"]
        if "checkpoint_dir" in training:
            config.checkpoint_dir = training["checkpoint_dir"]
        if "early_stopping_patience" in training:
            config.early_stopping_patience = training["early_stopping_patience"]
        if "features" in model:
            config.features = model["features"]
        if "dropout" in model:
            config.dropout = model["dropout"]

        loss_cfg = training.get("loss", {})
        if loss_cfg:
            config.loss.l1_weight = loss_cfg.get("l1_weight", 1.0)
            config.loss.ssim_weight = loss_cfg.get("ssim_weight", 0.5)
            config.loss.sam_weight = loss_cfg.get("sam_weight", 0.3)

    return config