"""Evaluate a scene checkpoint on the validation or test strip."""

import argparse
import json
from pathlib import Path

import torch

from csrt_fuse import load_model
from csrt_fuse.data import SCENES, Scene
from csrt_fuse.interventions import evaluate_event
from csrt_fuse.metrics import evaluate, predict_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scene", choices=SCENES, required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--event", type=Path, help="Optional two-source perturbation NPZ")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.checkpoint, scene=args.scene, device=args.device)
    ds = Scene.from_file(args.data, args.scene, args.split, model.scale)
    if args.event:
        results = evaluate_event(model, ds, args.event)
    else:
        results = evaluate(ds, predict_batch(model))
    report = json.dumps(
        dict(scene=args.scene, scale=model.scale, split=args.split, metrics=results),
        indent=2,
        default=lambda x: x.item(),
        allow_nan=False,
    )
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
