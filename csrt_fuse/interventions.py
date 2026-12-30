"""Four-sign response attribution for two disjoint spatial sources."""

from itertools import product

import numpy as np


def evaluate_four_sign_responses(model, H, M, footprint, S, T, directions):
    """Measure cross-region transfer, leakage outside the pair and source fidelity."""
    masks = np.stack([np.asarray(s, dtype=bool).reshape(-1) for s in (S, T)])
    if masks.shape != (2, 5184) or (masks[0] & masks[1]).any() or not masks.any(1).all():
        raise ValueError("Expected two nonempty disjoint 72 by 72 supports.")
    d = np.asarray(directions, dtype=np.float64)
    if (
        d.shape != (2, model.bands)
        or not np.isfinite(d).all()
        or (np.linalg.norm(d, axis=1) == 0).any()
    ):
        raise ValueError("Supply two nonzero spectral directions as rows.")
    R = model.main.R.detach().cpu().double().numpy()
    if np.max(abs(R @ d.T) / np.linalg.norm(d, axis=1)) > 1e-6:
        raise ValueError("Directions must lie in the null space of the MSI response.")
    reference = model(H, M).reshape(5184, -1).astype(float)
    coarse = footprint @ masks.T.astype(float)
    response = np.zeros((2, *reference.shape))
    drift = np.zeros_like(reference)
    interaction = np.zeros_like(reference)
    for u, v in product((1, -1), repeat=2):
        increment = coarse @ (np.array([[u], [v]]) * d)
        change = (
            model((H + increment.reshape(H.shape)).astype("f"), M).reshape(reference.shape)
            - reference
        )
        response[0] += 0.25 * u * change
        response[1] += 0.25 * v * change
        drift += 0.25 * change
        interaction += 0.25 * u * v * change
    target = masks[:, :, None] * d[:, None, :]
    energy = np.square(target).sum()

    def norm(a):
        return float(np.square(a).sum() / energy)

    slope = float(np.sum(response * target) / energy)
    outside = norm(response[:, ~masks.any(0)])
    cross = norm(response[0, masks[1]]) + norm(response[1, masks[0]])
    parallel = orthogonal = 0.0
    for y, mask, direction in zip(response, masks, d):
        magnitude = np.linalg.norm(direction)
        unit = direction / magnitude
        projection = y[mask] @ unit
        parallel += norm(projection - slope * magnitude)
        orthogonal += norm(y[mask] - projection[:, None] * unit)
    return dict(
        J=norm(response - target),
        s=slope,
        L=cross,
        E=outside,
        D_parallel=parallel,
        D_perpendicular=orthogonal,
        drift=norm(drift),
        interaction=norm(interaction),
    )


def evaluate_event(model, ds, path):
    with np.load(path, allow_pickle=False) as event:
        y, x = map(int, event["origin"])
        if y % ds.q or x % ds.q or not (0 <= y <= ds.h - 72 and 0 <= x <= ds.w - 72):
            raise ValueError("The origin must lie on the detector grid of the split.")
        H, M, X = ds.tile(y, x)
        for key, d in zip(("S", "T"), event["directions"]):
            mask = event[key].astype(bool).reshape(72, 72)
            if np.any(X[mask] < abs(d) - 1e-7):
                raise ValueError("Perturbations must preserve nonnegative spectra.")
        return evaluate_four_sign_responses(
            model, H, M, ds.footprint(y, x), event["S"], event["T"], event["directions"]
        )
