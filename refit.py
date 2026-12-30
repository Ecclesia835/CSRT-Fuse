"""Refit a scene model from frozen training statistics, without loading images."""

import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from csrt_fuse import load_model, save_model
from csrt_fuse.data import SCENES
from csrt_fuse.fitting import EXCLUDED
from csrt_fuse.reproduction import refit_model, run_name

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=SCENES, required=True)
    p.add_argument("--scale", type=int, choices=(3, 4), default=4)
    p.add_argument("--seed", type=int, choices=(17, 43, 73), default=17)
    p.add_argument("--variants", nargs="+", choices=tuple(EXCLUDED), default=["full"])
    p.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = p.parse_args()
    if args.scale == 3 and args.seed != 17:
        p.error("Only seed 17 is available at 3x.")
    torch.set_num_threads(1)
    name = run_name(args.scene, args.scale, args.seed)
    model = load_model(
        ROOT / "pretrained" / f"{name}.pt", scene=args.scene, scale=args.scale, seed=args.seed
    )
    path = ROOT / "reproduction" / "fits" / f"{name}.npz"
    with threadpool_limits(limits=1, user_api="blas"):
        for variant in args.variants:
            fitted = refit_model(model, path, variant)
            filename = name if variant == "full" else f"{name}_{variant}"
            out = args.output / f"{filename}.pt"
            if out.resolve().is_relative_to((ROOT / "pretrained").resolve()):
                p.error("Choose a directory outside pretrained/.")
            save_model(fitted, out, scene=args.scene, seed=args.seed, variant=variant)
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
