import os

import numpy as np

from src.data.dataset import get_dataloaders
from src.data.preprocessing import IncrementalHDF5Writer, split_dataset
from src.models.factory import build_model
from src.training.config import TrainingConfig, load_training_config
from src.training.reconstruction_trainer import ReconstructionTrainer
from src.training.trainer import CloudMaskTrainer


def _make_tiny_splits(tmp_path, include_aux: bool = False):
    full_h5 = str(tmp_path / "full.h5")
    with IncrementalHDF5Writer(full_h5, patch_size=64, flush_every=4, include_aux=include_aux) as w:
        for i in range(6):
            cloudy = np.random.rand(3, 64, 64).astype(np.float32)
            clear = np.random.rand(3, 64, 64).astype(np.float32)
            mask = (np.random.rand(1, 64, 64) > 0.5).astype(np.float32)
            if include_aux:
                sar = np.random.rand(2, 64, 64).astype(np.float32)
                temp = np.random.rand(3, 64, 64).astype(np.float32)
                w.add(cloudy, clear, mask, scene_id=i, sar=sar, temporal=temp)
            else:
                w.add(cloudy, clear, mask, scene_id=i)

    return split_dataset(full_h5, str(tmp_path / "splits"), chunk_size=2, group_by_scene=True)


def test_cloud_mask_and_reconstruction_trainers_with_resume(tmp_path):
    splits = _make_tiny_splits(tmp_path, include_aux=True)
    train_loader, val_loader = get_dataloaders(
        splits["train"], splits["val"], batch_size=2, patch_size=64, num_workers=0
    )

    # 1. CloudMaskTrainer
    mask_cfg = TrainingConfig(
        num_epochs=1, batch_size=2, patch_size=64,
        features=[16, 32, 64, 128], checkpoint_dir=str(tmp_path / "ckpt_mask"),
        warmup_epochs=0, mixed_precision=False,
    )
    mask_model = build_model("cloud_mask", features=mask_cfg.features)
    mask_trainer = CloudMaskTrainer(mask_model, train_loader, val_loader, mask_cfg)
    hist_m = mask_trainer.train()
    assert len(hist_m["val_iou"]) == 1
    assert os.path.exists(tmp_path / "ckpt_mask" / "best_model.pt")

    # 2. ReconstructionTrainer with Hybrid + SAR/temporal + SpectralRefinementHead + resume
    hyb_cfg = load_training_config("configs/hybrid.yaml")
    hyb_cfg.num_epochs = 1
    hyb_cfg.batch_size = 2
    hyb_cfg.patch_size = 64
    hyb_cfg.features = [16, 32, 64, 128]
    hyb_cfg.embed_dim = 64
    hyb_cfg.num_heads = 4
    hyb_cfg.warmup_epochs = 0
    hyb_cfg.mixed_precision = False
    hyb_cfg.checkpoint_dir = str(tmp_path / "ckpt_hyb")

    hybrid = build_model("hybrid", features=hyb_cfg.features, embed_dim=64, num_heads=4)
    refine = build_model("refinement")
    recon_trainer = ReconstructionTrainer(
        hybrid, train_loader, val_loader, hyb_cfg,
        model_name="hybrid_test", refinement_head=refine, use_adversarial=True,
    )
    hist_r = recon_trainer.train()
    assert len(hist_r["val_psnr"]) == 1
    assert recon_trainer.discriminator is not None
    best_ckpt = str(tmp_path / "ckpt_hyb" / "best_model.pt")
    assert os.path.exists(best_ckpt)

    # Resume check
    hyb_cfg.num_epochs = 2
    recon_trainer2 = ReconstructionTrainer(
        build_model("hybrid", features=hyb_cfg.features, embed_dim=64, num_heads=4),
        train_loader, val_loader, hyb_cfg,
        model_name="hybrid_test", refinement_head=build_model("refinement"),
    )
    recon_trainer2.load_checkpoint(best_ckpt)
    assert recon_trainer2.start_epoch == 1
    hist_r2 = recon_trainer2.train()
    assert len(hist_r2["val_psnr"]) == 2
