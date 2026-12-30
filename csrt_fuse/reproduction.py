"""Utilities for the scene checkpoints and frozen training moments."""

import numpy as np

from .data import SCENES
from .fitting import fit_coefficients
from .geometry import spectral
from .model import CSRTFuse


def run_name(scene, scale, seed):
    return f"{scene}_x{scale}_s{seed}"


def runs(scene=None, scale=None, seed=None):
    for q in (4, 3):
        for name in SCENES:
            for s in (17, 43, 73) if q == 4 else (17,):
                if scene in (None, name) and scale in (None, q) and seed in (None, s):
                    yield name, q, s


def test_input(bands, scale):
    """Deterministic synthetic reflectances at the checkpoint's spectral resolution."""
    y, x = np.mgrid[:72, :72]
    t = np.linspace(0.0, 1.0, bands)
    cube = (
        0.13
        + 0.035 * np.sin(x[..., None] / 6 + 4 * t)
        + 0.04 * (y[..., None] > x[..., None]) * (1 - t)
        + 0.08 * t**2
    )
    h = cube.reshape(72 // scale, scale, 72 // scale, scale, bands).mean((1, 3))
    return h.astype("f"), (cube @ spectral(bands).T).astype("f")


def signature(output):
    return output.reshape(5184, -1)[[0, 71, 935, 2628, 3751, 5112, 5183]]


def replay_fit(path, variant):
    """Solve the joint objective on archived image and source-response statistics."""
    with np.load(path, allow_pickle=False) as z:

        def extract(prefix):
            return {k[len(prefix) :]: z[k] for k in z.files if k.startswith(prefix)}

        return fit_coefficients(extract("image_"), extract("event_"), variant)


def refit_model(model, path, variant):
    c = replay_fit(path, variant)
    return CSRTFuse(model.main, model.auxiliary, model.post, c)
