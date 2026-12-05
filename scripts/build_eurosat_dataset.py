"""
Build an HDF5 cloud-removal dataset from real Sentinel-2 EuroSAT imagery
using streaming chunked writes (RAM-safe for Google Colab free tier).

Usage:
    python scripts/build_eurosat_dataset.py --max_samples 5000 --output_dir data/real
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import (
    create_eurosat_dataset,
    split_dataset,
    verify_h5_dataset,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eurosat_root", type=str, default="data/raw/eurosat")
    parser.add_argument("--output_dir", type=str, default="data/processed/real")
    parser.add_argument("--max_samples", type=int, default=5000)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--flush_every", type=int, default=100)
    parser.add_argument("--aux", action="store_true", help="Include synthetic SAR/temporal channels")
    parser.add_argument("--no_download", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    full_h5 = os.path.join(args.output_dir, "real_dataset.h5")

    if not os.path.exists(full_h5):
        create_eurosat_dataset(
            root_dir=args.eurosat_root,
            output_h5_path=full_h5,
            max_samples=args.max_samples,
            patch_size=args.patch_size,
            flush_every=args.flush_every,
            download=not args.no_download,
            include_aux=args.aux,
        )
    else:
        print(f"Existing HDF5 found, skipping build: {full_h5}")

    splits_dir = os.path.join(args.output_dir, "splits")
    if not os.path.exists(os.path.join(splits_dir, "train.h5")):
        split_paths = split_dataset(
            h5_path=full_h5,
            output_dir=splits_dir,
            train_ratio=0.70,
            val_ratio=0.15,
            chunk_size=args.flush_every,
        )
    else:
        split_paths = {
            s: os.path.join(splits_dir, f"{s}.h5")
            for s in ("train", "val", "test")
        }

    for _, path in split_paths.items():
        verify_h5_dataset(path)


if __name__ == "__main__":
    main()
