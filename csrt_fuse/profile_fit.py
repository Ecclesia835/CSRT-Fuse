"""Constrained spatial profiles and nonexpansive spectral reference for CSRT-Fuse."""

from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize

from .spectral import MODES, clipped


def fit_profiles(g):
    """Fit five nonnegative, six-knot spatial profiles."""
    identity = np.eye(31)
    modes = ["edge", "block", "weak", "texture", "middle"]
    Q = {k: x / max(1.0e-14, x[0, 0]) for k, x in g.items() if x.ndim == 2}
    J = 0.55 * Q["MSE"] + 0.35 * Q["rel"]
    for w, k in zip([0.25, 0.14, 0.14, 0.14, 0.13], modes):
        J += w * (Q[k + "J"] + 0.7 * Q[k + "E"])
    J += 0.00008 * np.diag(np.r_[0, np.ones(30)])
    for ch in range(5):
        v = identity[1 + 6 * ch : 7 + 6 * ch]
        D = v[1:] - v[:-1]
        J += 0.0002 * D.T @ D
    goals = {
        "MSE": 1.003,
        "rel": 1.004,
        "edgeJ": 1.0,
        "blockJ": 1.0,
        "weakJ": 1.0,
        "textureJ": 1.001,
        "middleJ": 1.001,
        "edgeE": 1.0,
        "blockE": 1.0,
        "weakE": 1.0,
        "middleE": 1.001,
    }
    A = np.stack([Q[k] for k in goals])
    b = np.array(list(goals.values()))
    C = np.stack([g[k + "s"] / g[k + "s"][0] for k in modes])
    u = np.array([0.999, 0.999, 0.999, 0.998, 0.999])

    def val(x):
        v = np.r_[1.0, x]
        s = J @ v
        return (v @ s - J[0, 0]) * 1000, 2000 * s[1:]

    def con(x):
        v = np.r_[1.0, x]
        return 100 * np.r_[b - A @ v @ v, C @ v - u]

    def jac(x):
        return 100 * np.vstack([-2 * (A @ np.r_[1.0, x]), C])[:, 1:]

    result = minimize(
        val,
        np.zeros(30),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * 30,
        constraints=dict(type="ineq", fun=con, jac=jac),
        options=dict(maxiter=400, ftol=1.0e-10),
    )

    if con(result.x).min() < -1.0e-5 or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Spatial profile fit failed: {result.message}")
    return result.x.reshape(5, 6)


def profile_basis(knot):
    m = np.zeros((len(knot), 9, 44))
    m[:, 0, 0] = 1
    for i in range(7):
        m[:, i + 1, 1 + i * 6 : 7 + i * 6] = knot
    m[:, 8, 43] = 1.0
    return m


def polynomial(g, x, d):
    return np.array([x @ g @ x, 2 * d @ g @ x, d @ g @ d])


def path_limit(poly, cap):
    def value(t):
        return poly[0] + t * (poly[1] + t * poly[2]) - cap

    if value(1.0) <= 1.0e-13:
        return 1.0
    if value(0.0) >= 0.0:
        return 0.0
    return brentq(value, 0.0, 1.0)


def allocate_profiles(knots, dense, cluster, dense_noise, cluster_noise):
    """Choose the lift on the path with half of the excess noise budget."""
    basis = profile_basis(knots)

    def gram(noise):
        g = (basis.transpose(0, 2, 1) @ (noise @ basis)).sum(0)
        return (g + g.T) / 2

    g = gram(dense_noise)
    unit, lift = np.eye(44)[[0, -1]]
    ref = np.r_[1.0, cluster.flatten(), np.zeros(13)]
    eq = np.r_[1.0, dense.flatten(), np.zeros(13)]
    cost = ref @ gram(cluster_noise) @ ref
    full = (eq + lift) @ g @ (eq + lift)
    cap = cost + 0.5 * max(0.0, full - cost)
    poly = polynomial(g, eq, lift)
    beta = path_limit(poly, cap)
    tau = path_limit(polynomial(g, unit, eq - unit), cap) if poly[0] > cap else 1.0
    w = unit + tau * (eq - unit) + beta * lift
    if w @ g @ w > cap + 1.0e-8:
        raise RuntimeError("Infeasible reference noise budget.")
    return (basis @ w).T


def scaled_risks(raw, moments):
    """Normalize image and response terms at the uncorrected anchor."""
    r = {}
    for k in ("MSE", "rel", "tex", *(key + "J" for key in MODES)):
        G = raw[k + "G"] / moments[k][0, 0]
        r[k] = ((G + G.T) * 0.5, raw[k + "H"] / moments[k][0, 0])
    for mode in MODES:
        G = r[mode + "J"][0]
        r[mode + "D"] = (G / np.trace(G), np.zeros_like(G))
        key = mode + "s"
        r[key] = (None, raw[key] / (2 * moments[key][0]))
    return r


def solve_contraction(raw, moments, scale):
    """Constrained anchor transform with five half-space constraints."""
    r = scaled_risks(raw, moments)
    reg = 0.00045
    trust = 0.10
    eps = 2.0e-8
    limit = 1.0
    speed = 0.025
    max_iter = 12000 if scale == 3 else 2200
    n = len(r["MSE"][0])
    eye = np.eye(n)
    weight = {"MSE": 0.5, "rel": 0.35, "tex": 0.15}
    for k in MODES:
        weight[k + "D"] = trust / len(MODES)

    G = sum(v * r[k][0] for k, v in weight.items()) + reg * eye
    H = sum(v * r[k][1] for k, v in weight.items())
    B = np.stack([2 * r[k + "s"][1] for k in MODES])
    B /= np.linalg.norm(B, axis=(1, 2), keepdims=True)
    mu = speed
    Y = np.zeros((n, n))
    U = Y.copy()

    def system():
        chol = cho_factor(G + mu * eye)
        IV = cho_solve(chol, eye)
        V = (IV @ B).reshape(len(B), -1)
        A = B.reshape(len(B), -1)
        mat = V @ A.T
        choices = []
        for i in range(len(B) + 1):
            for j in combinations(range(len(B)), i):
                z = np.zeros_like(mat)
                if j:
                    z[np.ix_(j, j)] = np.linalg.inv(mat[np.ix_(j, j)])
                choices.append(z)
        return IV, V, A, mat, np.stack(choices)

    IV, V, A, mat, inv = system()
    for i in range(1, max_iter + 1):
        x = IV @ (mu * (Y - U) - H)
        a = A @ x.ravel()
        theta = -inv @ a
        feasible = np.flatnonzero(
            (theta >= -1.0e-9).all(1) & ((theta @ mat.T + a) >= -1.0e-9).all(1)
        )
        if not len(feasible):
            raise RuntimeError("Infeasible slope constraints.")
        v = theta[feasible[0]].clip(0)
        x = x + (v @ V).reshape(n, n)
        prev = Y
        z = 1.6 * x - 0.6 * Y
        Y = clipped(z + U, limit)
        U += z - Y
        d0 = np.linalg.norm(x - Y)
        d1 = mu * np.linalg.norm(prev - Y)
        if i % 25 == 0 or i == max_iter:
            D = mu * U
            K = H + D - (v @ A).reshape(n, n)
            dual = (
                -np.sum(K * np.linalg.solve(G, K))
                + 2 * np.trace(D)
                - 2 * limit * np.linalg.svd(D, compute_uv=False).sum()
            )
            prim = np.sum(Y * (G @ Y + 2 * H))
            margin = (A @ Y.ravel()).min()
            if max(abs(prim - dual), abs(min(0.0, margin)), d0, d1) < eps:
                break
            if d1 * 80 < d0 and mu < 0.25:
                mu *= 2
                U *= 0.5
                IV, V, A, mat, inv = system()
            elif d0 < d1 * 5 and mu > 0.0008:
                mu *= 0.5
                U *= 2
                IV, V, A, mat, inv = system()

    if (
        np.linalg.norm(Y + eye, 2) > 1.0 + 1.0e-9
        or margin <= -1.0e-6
        or abs(prim - dual) >= 1.0e-6
        or not np.isfinite(Y).all()
    ):
        raise RuntimeError(f"Initial spectral fit failed at {i} updates")
    return Y
