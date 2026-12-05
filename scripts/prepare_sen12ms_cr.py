"""
Ingest real paired Sentinel-1 + Sentinel-2 (SEN12MS-CR) GeoTIFFs into
LISS-IV-aligned (B03/B04/B08 + SAR VV/VH) streaming HDF5 train/val/test splits.

Usage:
    python scripts/prepare_sen12ms_cr.py --root_dir data/raw/sen12mscr --output_dir data/processed/sen12mscr
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.preprocessing import verify_h5_dataset
from src.data.sentinel2_loader import discover_sen12ms_cr_triplets, build_sen12ms_cr_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True, help="Root folder containing SEN12MS-CR ROIs")
    parser.add_argument("--output_dir", type=str, default="data/processed/sen12mscr")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--max_scenes", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    triplets = discover_sen12ms_cr_triplets(args.root_dir)
    if args.max_scenes:
        triplets = triplets[: args.max_scenes]

    print(f"Discovered {len(triplets)} paired (S1, S2-cloudy, S2-clear) scenes.")
    splits = build_sen12ms_cr_dataset(
        triplets=triplets,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        overlap=args.overlap,
    )
    for _, path in splits.items():
        verify_h5_dataset(path)


if __name__ == "__main__":
    main()
