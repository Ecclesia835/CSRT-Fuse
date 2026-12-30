"""Guide-dependent ridge operators T0, Tc and Tm."""

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from .geometry import axis


def detector_laplacian(side, device):
    diff = np.diff(np.eye(side), axis=0)
    lap = diff.T @ diff / 8
    return torch.tensor(
        np.kron(lap, np.eye(side)) + np.kron(np.eye(side), lap), device=device, dtype=torch.float32
    )


def ridge_weights(r, lam):
    """Log-linear interpolation across a shared bank of ridge values."""
    t = (r.log() - lam[0].log()) / (lam[1] / lam[0]).log()
    j = torch.arange(len(lam), device=r.device)[:, None]
    return (1.0 - (j - t.clamp(0, len(lam) - 1)).abs()).clamp_min(0) * torch.clamp(
        lam[-1] / r, max=1
    )[None]


def build_ridge_inverses(A, U, ridge):
    gram = A @ U
    symmetric = (gram + gram.T) * 0.5
    return torch.linalg.inv_ex(
        symmetric[None] + ridge[:, None, None] * torch.eye(len(gram), device=gram.device)
    ).inverse


def apply_transfer(U, inverses, weights, rhs):
    """Apply shared inverses to a stack of [detectors, bands] right-hand sides."""
    count, n, b = rhs.shape
    solved = inverses @ rhs.transpose(0, 1).reshape(n, -1)
    mixed = (solved.reshape(len(weights), n, count, b) * weights[:, None, None, :]).sum(0)
    return (U @ mixed.reshape(n, -1)).reshape(len(U), count, b).transpose(0, 1)


def response_fields(U, inverses, weights, patterns):
    """Apply transfer to spatial templates, retaining the spectral index."""
    return weights.T @ (U @ (inverses @ patterns)).transpose(0, 1)


def local_cross_covariance(net, m):
    """Compute C_l A^T in row blocks to bound memory on large spectral cubes."""

    def mean_image(k):
        return avg_pool2d(m, k, 1, k // 2, count_include_pad=False).flatten(2).transpose(1, 2)[0]

    g = mean_image(3)
    high = g - mean_image(9)
    x = g / (0.009 + 0.85 * high.square().sum(1).mean().sqrt())
    ax = torch.as_tensor(axis(72, net.q).toarray(), device=m.device, dtype=m.dtype)
    blocks = []
    for i in range(0, 5184, 1296):
        d = torch.cdist(x[i : i + 1296], x, compute_mode="donot_use_mm_for_euclid_dist")
        space = (
            torch.cdist(net.xy[i : i + 1296], net.xy, compute_mode="donot_use_mm_for_euclid_dist")
            .div_(-9.0)
            .exp_()
        )
        kernel = d.square_().mul_(-0.5).exp_().mul_(0.92).add_(0.08).mul_(space)
        blocks.append((ax @ kernel.view(-1, 72, 72) @ ax.T).reshape(-1, net.A.shape[0]))
    return torch.cat(blocks)
