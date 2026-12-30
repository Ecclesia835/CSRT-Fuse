"""Run a small, self-contained fusion experiment on simulated reflectance data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from csrt_fuse import load_model, save_model
from csrt_fuse.data import Scene
from csrt_fuse.metrics import evaluate, predict_batch
from csrt_fuse.training import train_scene


def sample_cube(size, seed):
    """Generate smooth spectra from spatially varying mixtures of four materials."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size] / size
    bands = np.linspace(0, 1, 12)
    curves = np.array(
        [
            0.1 + 0.32 * bands,
            0.3 - 0.18 * bands,
            0.23 + 0.12 * np.sin(6 * bands),
            0.14 + 0.23 * np.exp(-(((bands - 0.6) / 0.15) ** 2)),
        ]
    )
    weights = np.stack(
        [
            1.0 + 0.5 * np.sin(8 * x),
            0.5 + y,
            (x + 0.6 * y > 0.76) * 2.0,
            ((x - 0.35) ** 2 + (y - 0.53) ** 2 < 0.05) * 2.0,
        ],
        -1,
    )
    weights += rng.uniform(0, 0.18, weights.shape)
    cube = (weights / weights.sum(-1, keepdims=True)) @ curves
    return (cube + rng.normal(0, 0.006, cube.shape)).astype("f")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", type=int, choices=(3, 4), default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, help="Keep the illustrative model and test window here")
    args = p.parse_args()
    torch.set_num_threads(1)
    train = Scene(sample_cube(84, 17), "Example", "train", args.scale)
    val = Scene(sample_cube(72, 43), "Example", "val", args.scale)
    test = Scene(sample_cube(72, 73), "Example", "test", args.scale)
    print("Synthetic example with two updates per prior and four fitting windows.")
    model = train_scene(train, val, steps=2, device=args.device, spectral_windows=4, fit_windows=4)[
        "full"
    ]
    with TemporaryDirectory() as temp:
        folder = args.output or Path(temp)
        path = folder / "Example.pt"
        save_model(model, path, scene="Example", seed=17)
        loaded = load_model(path, device=args.device)
        H, M, X = test.tile(0, 0)
        Y = loaded(H, M)
        np.testing.assert_allclose(Y, model(H, M), rtol=1e-5, atol=1e-6)
        scores = evaluate(test, predict_batch(loaded))
        print(f"H {H.shape}  M {M.shape}  output {Y.shape}")
        print(f"Synthetic PSNR {scores['PSNR']:.3f} dB   SAM {scores['SAM']:.3f} degrees")
        if args.output:
            np.savez(folder / "window.npz", H=H, M=M, X=X)
            np.save(folder / "prediction.npy", Y)
            print(f"Saved example files to {folder}")


if __name__ == "__main__":
    main()
