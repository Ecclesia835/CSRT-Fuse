"""Pack two trained priors and fitted transfer parameters into one checkpoint."""

import argparse

import numpy as np
import torch

from csrt_fuse import CSRTFuse, save_model
from csrt_fuse.checkpoint import coefficients_from_array, prior_from_state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", required=True)
    p.add_argument("--auxiliary", required=True)
    p.add_argument("--parameters", required=True, help="NPZ containing post and weights")
    p.add_argument("--scene", required=True)
    p.add_argument("--scale", type=int, default=4, choices=(3, 4))
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    priors = []
    for path in [args.main, args.auxiliary]:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        for key, expected in (
            ("q", args.scale),
            ("scale", args.scale),
            ("seed", args.seed),
            ("scene", args.scene),
        ):
            if key in obj and obj[key] != expected:
                raise ValueError(f"Checkpoint {path} has inconsistent {key}.")
        priors.append(prior_from_state(obj.get("model", obj), args.scale, "cpu"))
    with np.load(args.parameters, allow_pickle=False) as f:
        model = CSRTFuse(*priors, f["post"], coefficients_from_array(f["weights"]))
    save_model(model, args.output, scene=args.scene, seed=args.seed)


if __name__ == "__main__":
    main()
