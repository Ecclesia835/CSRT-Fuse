"""Portable checkpoints for a pair of priors and a fitted spectral transfer."""

from pathlib import Path

import numpy as np
import torch

from .model import CSRTFuse
from .prior import MSIConditionedPrior


def coefficients_from_array(values):
    """Read a compact vector or a sparse, anchored coefficient dictionary."""
    c = np.asarray(values, dtype=np.float64)
    if not np.isfinite(c).all():
        raise ValueError("Non-finite coefficients.")
    if c.shape == (24,):
        return c
    active = [1, 2, 3, 5, 7, 8, 11, 12, *range(21, 29), 29, 30, 31, 32, 34, 36, 37, 38]
    if c.shape != (40,) or c[0] != 1 or np.any(np.delete(c, [0, *active])):
        raise ValueError("Expected 24 coefficients or the 40-entry anchored dictionary.")
    return c[active]


def prior_from_state(state, scale, device):
    prior = MSIConditionedPrior(len(state["mu"]), scale)
    prior.load_state_dict(state, strict=True)
    if (prior.ratios <= 0).any() or not all(
        t.isfinite().all() for t in prior.state_dict().values()
    ):
        raise ValueError("Invalid prior state.")
    return prior.to(device).eval()


def save_model(model, path, *, scene, seed, variant="full"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        format="csrt-fuse-v1",
        scene=scene,
        scale=model.scale,
        seed=int(seed),
        variant=variant,
        main=model.main.state_dict(),
        auxiliary=model.auxiliary.state_dict(),
        post=model.post.cpu(),
        coefficients=torch.tensor(model.alpha + model.beta + model.gamma, dtype=torch.float64),
    )
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(record, temp)
    temp.replace(path)


def load_model(path=None, *, scene=None, scale=None, seed=None, device="cpu", root="checkpoints"):
    """Load a checkpoint by filename or resolve a scene, scale and seed."""
    if path is None:
        if scene is None:
            raise ValueError("Supply a checkpoint path or scene name.")
        scale = 4 if scale is None else scale
        seed = 17 if seed is None else seed
        path = Path(root) / f"{scene}_x{scale}_s{seed}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "csrt-fuse-v1":
        raise ValueError("Expected a CSRT-Fuse checkpoint.")
    for k, value in (("scene", scene), ("seed", seed), ("scale", scale)):
        if value is not None and state[k] != value:
            raise ValueError(f"Wrong checkpoint {k}: {state[k]}")
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    main, aux = (prior_from_state(state[k], state["scale"], device) for k in ("main", "auxiliary"))
    return CSRTFuse(main, aux, state["post"], coefficients_from_array(state["coefficients"]))
