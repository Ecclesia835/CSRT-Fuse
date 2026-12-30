"""Separable detector footprints and four-band spectral response."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.special import ndtr

H_SD, M_SD = 0.0025, 0.0015


def spectral(b):
    u = np.linspace(0.0, 1.0, b)
    c = np.array([0.12, 0.31, 0.50, 0.81])[:, None]
    w = np.array([0.05, 0.04, 0.037, 0.09])[:, None]
    r = np.exp(-0.5 * ((u - c) / w) ** 2)
    return r / r.sum(1, keepdims=True)


def spatial(n, q):
    assert n % q == 0
    d = np.arange(n)[None, :] - ((np.arange(n // q)[:, None] + 0.5) * q - 0.5)
    s = 0.4 * q
    a = ndtr((d + q / 2) / s) - ndtr((d - q / 2) / s)
    a[np.abs(d) > q / 2 + 3.5 * s] = 0.0
    return a / a.sum(1, keepdims=True)


@lru_cache(8)
def axis(n, q):
    return sparse.csr_matrix(spatial(n, q))


@lru_cache(2)
def geometry(q):
    if q not in (3, 4):
        raise ValueError("Supported scale factors are 3 and 4.")
    A = sparse.kron(axis(72, q), axis(72, q), format="csr")
    coords = np.arange(72)
    kernel = np.exp(-0.5 * ((coords[:, None] - coords) / (q * 0.38)) ** 2)
    weighted = kernel @ axis(72, q).T.toarray()
    U = np.kron(weighted, weighted)
    U[U < 1e-10] = 0.0
    centers = (np.arange(72 // q) + 0.5) * q - 0.5
    tents = np.maximum(1 - abs(centers[:, None] - ((np.arange(6) + 0.5) * 12 - 0.5)) / 12, 0)
    C = axis(72, q).toarray().T @ tents
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    return SimpleNamespace(
        A=A, U=sparse.csr_matrix(U), P=np.kron(C, C), At1=np.asarray(A.sum(0)).ravel()[:, None]
    )
