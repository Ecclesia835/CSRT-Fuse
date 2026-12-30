"""Measure the two-source response of the full and base models on disjoint test windows."""

import argparse
import csv
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from csrt_fuse import load_model
from csrt_fuse.data import SCENES, Scene
from csrt_fuse.interventions import evaluate_four_sign_responses
from csrt_fuse.paired_sources import label_strip, paired_windows
from csrt_fuse.reproduction import refit_model, run_name, runs

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--scene", choices=SCENES, required=True)
    p.add_argument("--scale", type=int, choices=(3, 4), default=4)
    p.add_argument("--seed", type=int, choices=(17, 43, 73))
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    ids = list(runs(args.scene, args.scale, args.seed))
    if not ids:
        p.error("Only seed 17 is available at 3x.")
    torch.set_num_threads(1)
    ds = Scene.from_file(args.data, args.scene, "test", args.scale)
    labels = label_strip(args.labels, args.scene, "test")
    records = []
    for scene, scale, seed in ids:
        name = run_name(scene, scale, seed)
        full = load_model(
            ROOT / "pretrained" / f"{name}.pt",
            device=args.device,
            scene=scene,
            scale=scale,
            seed=seed,
        )
        models = {"full": full}
        if scale == 4:
            models["base"] = refit_model(full, ROOT / "reproduction/fits" / f"{name}.npz", "base")
        for y, x, h, m, (s, t, d, gap) in paired_windows(ds, labels):
            footprint = ds.footprint(y, x)
            for variant, model in models.items():
                stats = evaluate_four_sign_responses(model, h, m, footprint, s, t, d)
                total = stats["E"] + stats["L"]
                adjusted = total / stats["s"] ** 2 if abs(stats["s"]) > 1.0e-10 else None
                records.append(
                    dict(
                        scene=scene,
                        scale=scale,
                        seed=seed,
                        variant=variant,
                        y=y,
                        x=x,
                        gap=gap,
                        **stats,
                        total=total,
                        adjusted_total=adjusted,
                    )
                )
        print(f"{name} complete", flush=True)
    if not records:
        print("No feasible different-class pairs in this test strip.")
        return
    out = args.output or Path("outputs") / f"{args.scene}_x{args.scale}_pairs.csv"
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} measurements to {out}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
