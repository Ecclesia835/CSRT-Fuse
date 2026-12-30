"""Recalculate fusion scores from the original scene cubes, using the test strips only."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from csrt_fuse import load_model
from csrt_fuse.data import SCENES, Scene
from csrt_fuse.metrics import evaluate, predict_batch
from csrt_fuse.reproduction import run_name, runs

ROOT = Path(__file__).resolve().parent
METRICS = ("PSNR", "SAM", "ERGAS", "RMSE", "SSIM")


def summarize(rows):
    """Give each seed equal weight within a scene, then weight scenes equally."""
    for scale in (4, 3):
        means = []
        for scene in SCENES:
            scores = [
                [r[k] for k in METRICS] for r in rows if r["scale"] == scale and r["scene"] == scene
            ]
            if not scores:
                continue
            avg = np.mean(scores, axis=0)
            means.append(avg)
            yield dict(scene=scene, scale=scale, seed="mean", **dict(zip(METRICS, avg)))
        if len(means) == len(SCENES):
            yield dict(
                scene="All", scale=scale, seed="mean", **dict(zip(METRICS, np.mean(means, axis=0)))
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder containing <scene>.mat or <scene>.npy files",
    )
    p.add_argument("--checkpoints", type=Path, default=ROOT / "pretrained")
    p.add_argument("--scene", choices=SCENES)
    p.add_argument("--scale", type=int, choices=(3, 4))
    p.add_argument("--seed", type=int, choices=(17, 43, 73))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("outputs/benchmark.csv"))
    args = p.parse_args()
    pending = list(runs(args.scene, args.scale, args.seed))
    if not pending:
        p.error("Only seed 17 is available at 3x.")
    with (ROOT / "reproduction/scores.csv").open(newline="") as f:
        history = {run_name(r["scene"], r["scale"], r["seed"]): r for r in csv.DictReader(f)}
    records = []
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"), args.output.open("w", newline="") as f:
        fields = ["scene", "scale", "seed", *METRICS, *["delta_" + k for k in METRICS]]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        ds = None
        for scene, q, seed in pending:
            name = run_name(scene, q, seed)
            if ds is None or (ds.name, ds.q) != (scene, q):
                ds = None
                paths = [args.data_dir / f"{scene}.{ext}" for ext in ("mat", "npy")]
                matches = [path for path in paths if path.is_file()]
                if len(matches) != 1:
                    p.error(f"Expected exactly one input file for {scene} in {args.data_dir}")
                ds = Scene.from_file(matches[0], scene, "test", q)
            model = load_model(
                args.checkpoints / f"{name}.pt", scene=scene, scale=q, seed=seed, device=args.device
            )
            scores = evaluate(ds, predict_batch(model))
            r = dict(scene=scene, scale=q, seed=seed, **{k: scores[k] for k in METRICS})
            r.update({"delta_" + k: r[k] - float(history[name][k]) for k in METRICS})
            writer.writerow(r)
            f.flush()
            records.append(r)
            print(f"{name}   PSNR {r['PSNR']:.6f}   SAM {r['SAM']:.6f}", flush=True)
            del model
        writer.writerows(summarize(records))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
