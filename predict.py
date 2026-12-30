"""Fuse normalized LR-HSI and HR-MSI observations from an NPZ file."""

import argparse
from pathlib import Path

import numpy as np
import torch

from csrt_fuse import load_model
from csrt_fuse.data import starts


def reconstruct(model, H, M):
    """Cover the whole image and average overlapping end windows."""
    q = model.scale
    height, width = M.shape[:2]
    if (
        height % q
        or width % q
        or H.shape != (height // q, width // q, model.bands)
        or M.shape != (height, width, 4)
    ):
        raise ValueError("Incompatible spatial dimensions or spectral channels.")
    result = np.zeros((height, width, model.bands), np.float32)
    count = np.zeros((height, width, 1), np.float32)
    for y in starts(height):
        for x in starts(width):
            fine = np.s_[y : y + 72, x : x + 72]
            coarse = np.s_[y // q : (y + 72) // q, x // q : (x + 72) // q]
            result[fine] += model(H[coarse], M[fine])
            count[fine] += 1
    result /= count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Normalized HWC arrays with keys H and M")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.checkpoint, device=args.device)
    with np.load(args.input, allow_pickle=False) as pair:
        y = reconstruct(model, pair["H"], pair["M"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, y)
    print(f"Reconstructed {y.shape}")


if __name__ == "__main__":
    main()
