"""Train scene-specific CSRT-Fuse models and fit the requested ablations."""

import argparse
from pathlib import Path

import torch

from csrt_fuse import save_model
from csrt_fuse.data import SCENES, Scene
from csrt_fuse.fitting import EXCLUDED
from csrt_fuse.training import train_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=SCENES)
    parser.add_argument("--data", required=True, type=Path, help="Raw MAT or NPY scene cube")
    parser.add_argument("--scale", type=int, choices=(3, 4), default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=12000, help="Updates per prior")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--spectral-windows", type=int, default=192)
    parser.add_argument("--fit-windows", type=int, default=64)
    parser.add_argument("--variants", nargs="+", default=["full"], choices=list(EXCLUDED))
    parser.add_argument(
        "--priors", nargs=2, metavar=("MAIN", "AUXILIARY"), help="Two trained prior state files"
    )
    parser.add_argument("--save-priors", type=Path, help="Save the selected priors before fitting")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--post", help="NPZ containing the fixed spectral correction P")
    inputs.add_argument(
        "--reference", help="NPZ containing theta, alpha and post for spectral fitting"
    )
    parser.add_argument(
        "--reuse",
        type=Path,
        help="Reuse both priors and the fitted spectral map from a checkpoint. With --reference, refit the map.",
    )
    parser.add_argument(
        "--save-reference",
        type=Path,
        help="Save the estimated profiles and the initial spectral correction as an NPZ.",
    )
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(
        (Path(__file__).resolve().parent / "pretrained").resolve()
    ):
        parser.error("Choose a directory outside pretrained/.")
    if args.reuse and (args.priors or args.post or args.save_priors):
        parser.error(
            "--reuse supplies both trained priors. Omit --priors, --post and --save-priors."
        )
    if args.save_reference and (args.post or (args.reuse and not args.reference)):
        parser.error("Saving a reference requires a spectral fit.")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(1)
    train, val = [
        Scene.from_file(args.data, args.scene, role, args.scale) for role in ("train", "val")
    ]
    models = train_scene(
        train,
        val,
        steps=args.steps,
        seed=args.seed,
        device=args.device,
        spectral_windows=args.spectral_windows,
        fit_windows=args.fit_windows,
        post_path=args.post,
        reference_path=args.reference,
        variants=args.variants,
        prior_paths=args.priors,
        save_priors=args.save_priors,
        save_reference=args.save_reference,
        reuse=args.reuse,
    )
    for variant, model in models.items():
        suffix = "" if variant == "full" else "_" + variant
        path = args.output / f"{args.scene}_x{args.scale}_s{args.seed}{suffix}.pt"
        save_model(model, path, scene=args.scene, seed=args.seed, variant=variant)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
