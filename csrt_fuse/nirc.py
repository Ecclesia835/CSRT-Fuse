"""Nullspace-Invariant Residual Calibration (NIRC)."""

import torch

from .geometry import H_SD, M_SD


def prepare_backprojection(net):
    """Diagonalize the four-channel covariance once, in double precision."""
    R, A = net.R.double(), net.A.double()
    vals, vectors = torch.linalg.eigh(R @ R.T)
    eye = torch.eye(len(A), device=A.device)
    gram = (A @ A.T)[None] + ((H_SD / M_SD) ** 2 * vals)[:, None, None] * eye
    return vectors.float(), torch.linalg.inv_ex(gram).inverse.float()


def weighted_backprojection(v, net, system):
    vectors, inverses = system
    a = v @ vectors
    b = inverses @ a.permute(2, 1, 0)
    return net.A.T @ (b.permute(2, 1, 0) @ vectors.T)


def nirc_transfer_inputs(v, net, laplacian):
    """Right-hand sides for beta_1 and beta_2 in T0."""
    zv = (v @ net.pinv) @ net.axes
    return zv, laplacian @ zv


def nirc_backprojection(v, v0, net, system, beta):
    """Yield the three pairs of lifted corrections after spectral remapping."""
    Q = net.A.T / net.sums
    yield Q @ (beta[2] * (v @ net.pinv) + beta[3] * (v @ net.gain))
    for start, residual in ((4, v), (6, v0)):
        y = weighted_backprojection(residual[None], net, system)[0]
        yield y @ (beta[start] * net.pinv + beta[start + 1] * net.gain)
