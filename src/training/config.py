"""
Training configuration using Python dataclasses.
Faithfully loads model, training, optimization, and loss parameters from YAML.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class LossConfig:
    l1_weight: float = 1.0
    ssim_weight: float = 0.5
    sam_weight: float = 0.2
    edge_weight: float = 0.15
    perceptual_weight: float = 0.0
    use_perceptual: bool = False
    adversarial_weight: float = 0.05
    use_adversarial: bool = False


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
    embed_dim: int = 128
    num_heads: int = 4

    # Training
    batch_size: int = 8
    patch_size: int = 256
    num_epochs: int = 50
    learning_rate: float = 0.0002
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    mixed_precision: bool = True

    # Scheduler
    scheduler: str = "cosine"
    warmup_epochs: int = 3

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
    """Load config from YAML, falling back to sensible defaults."""
    config = TrainingConfig()

    if yaml_path and os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f) or {}

        training = data.get("training", {})
        model = data.get("model", {})
        logging_cfg = data.get("logging", {})

        for key in [
            "batch_size", "patch_size", "num_epochs", "learning_rate",
            "weight_decay", "gradient_clip", "mixed_precision",
            "scheduler", "warmup_epochs", "checkpoint_dir",
            "save_every", "early_stopping_patience"
        ]:
            if key in training:
                setattr(config, key, training[key])

        for key in ["features", "dropout", "embed_dim", "num_heads"]:
            if key in model:
                setattr(config, key, model[key])
        if "name" in model:
            config.model_name = model["name"]

        loss_cfg = training.get("loss", {})
        if loss_cfg:
            config.loss.l1_weight = loss_cfg.get("l1_weight", config.loss.l1_weight)
            config.loss.ssim_weight = loss_cfg.get("ssim_weight", config.loss.ssim_weight)
            config.loss.sam_weight = loss_cfg.get("sam_weight", config.loss.sam_weight)
            config.loss.edge_weight = loss_cfg.get("edge_weight", config.loss.edge_weight)
            config.loss.perceptual_weight = loss_cfg.get("perceptual_weight", config.loss.perceptual_weight)
            config.loss.use_perceptual = loss_cfg.get(
                "use_perceptual", config.loss.perceptual_weight > 0 and config.loss.use_perceptual
            )
            config.loss.adversarial_weight = loss_cfg.get("adversarial_weight", config.loss.adversarial_weight)
            config.loss.use_adversarial = bool(loss_cfg.get("use_adversarial", config.loss.use_adversarial))

        if "wandb" in logging_cfg:
            config.use_wandb = bool(logging_cfg["wandb"])

    return config
