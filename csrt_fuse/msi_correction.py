"""MSI-only terms. Only the main prior uses all eight orientations."""

import torch

from .prior import flat, image


def align(v, i):
    if i & 4:
        v = v.transpose(2, 3)
    if i & 2:
        v = v.flip(2)
    if i & 1:
        v = v.flip(3)
    return v


def undo(v, i):
    if i & 1:
        v = v.flip(3)
    if i & 2:
        v = v.flip(2)
    if i & 4:
        v = v.transpose(2, 3)
    return v


def orientation_mean_delta(net, m, x):
    out = 0.0
    for start in [1, 5]:
        group = list(range(start, min(8, start + 4)))
        yy = image(net.predict_mean(torch.cat([align(m, j) for j in group])))
        for i, j in enumerate(group):
            out = out + (flat(undo(yy[i : i + 1], j))[0] - x)
    return out / 8.0


def msi_correction(delta, group_delta, residual, projection, net, gamma):
    """The two feedback terms are applied in the shared main inverse."""
    return (
        gamma[0] * delta + gamma[2] * (delta @ projection),
        gamma[3] * group_delta + gamma[4] * (group_delta @ projection),
        residual @ (gamma[5] * net.pinv + gamma[6] * net.gain),
    )
