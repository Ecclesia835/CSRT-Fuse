"""Check the packaged models and replay the joint coefficient fits without scene data."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from csrt_fuse import load_model
from csrt_fuse.data import SCENES
from csrt_fuse.fitting import EXCLUDED
from csrt_fuse.reference import SpectralReference
from csrt_fuse.reproduction import replay_fit, run_name, runs, signature, test_input

ROOT = Path(__file__).resolve().parent


def verify(scene, scale, seed, index, device):
    name = run_name(scene, scale, seed)
    checkpoint = ROOT / "pretrained" / f"{name}.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != index[name]:
        raise ValueError(f"Checkpoint checksum failed for {name}")
    model = load_model(checkpoint, scene=scene, scale=scale, seed=seed, device=device)
    fit = ROOT / "reproduction" / "fits" / f"{name}.npz"
    ref = SpectralReference.load(model.main, ROOT / "reproduction" / "references" / f"{name}.npz")
    if np.linalg.norm(np.eye(model.bands) + ref.post, 2) > 1.000001:
        raise ValueError(f"Invalid spectral reference for {name}")
    y = model(*test_input(model.bands, scale))
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite prediction")
    variants = tuple(EXCLUDED) if scale == 4 else ("full",)
    with np.load(fit, allow_pickle=False) as z:
        residual = np.max(abs(signature(y) - z["response_check"]))
        np.testing.assert_allclose(signature(y), z["response_check"], rtol=0, atol=3.0e-5)
        np.testing.assert_allclose(
            model.alpha + model.beta + model.gamma, z["target_full"], rtol=0, atol=1.0e-12
        )
        err = 0.0
        for variant in variants:
            c = replay_fit(fit, variant)
            target = z["target_" + variant]
            np.testing.assert_allclose(c, target, rtol=0, atol=1.0e-6)
            err = max(err, float(abs(c - target).max()))
    print(f"{name:<21}  sampled output error {residual:.3g}   fit error {err:.3g}", flush=True)
    return len(variants)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=SCENES)
    p.add_argument("--scale", type=int, choices=(3, 4))
    p.add_argument("--seed", type=int, choices=(17, 43, 73))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    pending = list(runs(args.scene, args.scale, args.seed))
    if not pending:
        p.error("Only seed 17 is available at 3x.")
    with (ROOT / "pretrained/index.csv").open(newline="") as f:
        index = {
            run_name(r["scene"], r["scale"], r["seed"]): r["sha256"] for r in csv.DictReader(f)
        }
    with threadpool_limits(limits=1, user_api="blas"):
        count = sum(verify(*rid, index, args.device) for rid in pending)
    print(f"Passed {len(pending)} model checks and {count} coefficient fits.")


if __name__ == "__main__":
    main()
