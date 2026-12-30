"""Constrained spectral remapping from image and single-source response moments."""

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from .patterns import interventions
from .prior import as_image_tensor, flat
from .transfer import build_ridge_inverses

MODES = ("edge", "block", "weak", "texture", "middle")


def _accumulate(ds, net, h, m, x, rng, acc, reference):
    b = ds.b
    P, d = interventions(x.reshape(5184, b), m, ds.r, rng)
    ids = np.flatnonzero(P[:, 1])
    X = x.reshape(5184, b)[ids].astype(float)
    X -= X.mean(0)
    X -= X @ ds.r.T @ np.linalg.solve(ds.r @ ds.r.T, ds.r)
    X -= (X @ d)[:, None] * d
    cov = X.T @ X
    if np.trace(cov) <= 1.0e-15:
        raise ValueError("Training region has no usable residual spectral covariance.")

    def to(z):
        return torch.as_tensor(z, device=net.A.device, dtype=torch.float32)

    tail = net.axes.T @ to(cov / np.trace(cov)) @ net.axes
    a = to(d) @ net.axes
    probe = {"pc": torch.outer(a, a), "tail": tail}
    h, m, x = [as_image_tensor(z[None], net.A.device) for z in (h, m, x)]
    P = to(P)
    ids = torch.as_tensor(ids, device=net.A.device)
    X0, U = net(m)
    E = (flat(h) - net.A @ X0) @ net.axes
    AP = net.A @ P
    W = build_ridge_inverses(net.A, U[0], net.ridge)
    weights, r = net.precision()
    Z, F = reference.transfer(m, U, W, weights, r, E, AP)
    prior = ((X0 - flat(x)) @ net.axes)[0]

    def add(k, z):
        if k not in acc:
            acc[k] = z.double()
        else:
            acc[k] += z.double()

    def natural(k, z, c, w=1.0):
        add(k + "G", (w * z).T @ z)
        add(k + "H", (w * z).T @ c)
        add(k + "c", (c.square() * w).sum())

    def cen(z):
        return z[ids] - z[ids].mean(0)

    natural("MSE", Z, prior)
    natural("rel", Z, prior, 1.0 / (0.0007 + flat(x)[0].square().mean(1, keepdim=True)))
    natural("tex", cen(Z), cen(prior))
    for j, kind in enumerate(["edge", "block", "texture", "middle"]):
        y = F[:, :, j]
        p = P[:, j]
        A = y.T @ y
        H = (p @ y)[:, None]
        G = y.T @ (y * (p == 0)[:, None])
        for label, wt in (
            [
                ("block", len(ids) / 384.0),
                ("weak", AP[:, 0].square().sum() / AP[:, 1].square().sum()),
            ]
            if j == 1
            else [(kind, 1.0)]
        ):
            add(label + "q", wt * H[:, 0])
            add(label + "wt", wt * p.square().sum())
            for scheme, cov in probe.items():
                q = label + "_" + scheme
                add(q + "E", wt * G * cov)
                add(q + "G", wt * A * cov)
                add(q + "S", wt * H * cov)
                add(q + "c", wt * p.square().sum() * torch.trace(cov))


def system(raw, K0):
    zero = np.zeros_like(K0)
    eye = np.eye(len(K0))
    Q = {}
    slopes = {}
    wt = {"MSE": 0.5, "rel": 0.35, "tex": 0.15}
    for k in wt:
        Q[k] = (raw[k + "G"], raw[k + "H"], raw[k + "c"])
    for k in MODES:
        for part in ["pc", "tail"]:
            q = k + "_" + part
            Q[q + "E"] = (raw[q + "E"], zero, 0.0)
            Q[q + "J"] = (raw[q + "G"], -raw[q + "S"], raw[q + "c"])
            slopes[q] = raw[q + "S"] / raw[q + "c"]
            wt[q + "E"] = wt[q + "J"] = 0.005

    def risk(K):
        return {k: float((K * (G @ K + 2 * H)).sum() + c) for k, (G, H, c) in Q.items()}

    ref = risk(K0)
    assert min(ref.values()) > 0.0
    G = sum(Q[k][0] * (a / ref[k]) for k, a in wt.items()) + 0.00045 * eye
    G = (G + G.T) * 0.5
    H = sum(Q[k][1] * (a / ref[k]) for k, a in wt.items()) - 0.00045 * eye
    S = np.stack(list(slopes.values()))
    A = S / np.linalg.norm(S, axis=(1, 2), keepdims=True)
    return G, H, A


def clipped(C, limit=1.0):
    eye = np.eye(len(C))
    u, s, v = np.linalg.svd(eye + C, full_matrices=False)
    return (u * np.minimum(s, limit)) @ v - eye


def eigen(Q, z):
    v = Q.T @ z @ Q
    return np.linalg.eigvalsh(0.5 * (v + v.transpose(0, 2, 1)))


def project(Q, y):
    v = Q.T @ y @ Q
    val, vec = np.linalg.eigh(0.5 * (v + v.transpose(0, 2, 1)))
    u = Q @ vec
    return y - (u * val.clip(max=0.0)[:, None, :]) @ u.transpose(0, 2, 1)


def solve_spectral_map(G, H, A, K, Q, w, max_iter=32000):
    # Variable D := K_new-K. Separate ||K+D||<=1 and six linear inverse images of the PSD cone.
    identity = np.eye(len(K))
    A = A.reshape(len(A), -1)
    Y = np.zeros_like(K)
    U = Y.copy()
    Z = w * Y
    W = Z.copy()
    M = H + G @ K
    mu = 0.025
    last = 0.0
    L2 = 1.0 + np.sum(w * w, 0)
    for i in range(1, max_iter + 1):
        if last != mu:
            IV = cho_solve(cho_factor(G + mu * identity * L2), identity)
            F = (IV @ A.reshape(len(A), *G.shape)).reshape(len(A), -1)
            D = A @ F.T
            L = np.linalg.cholesky((D + D.T) * 0.5)
            last = mu
        X = IV @ (mu * (Y - U + np.sum(w * (Z - W), 0)) - M)
        nu, _ = nnls(L.T, np.linalg.solve(L, -A @ X.ravel()), maxiter=500)
        X += (nu @ F).reshape(Y.shape)
        old = Y
        past = Z
        a = 1.6 * X - 0.6 * old
        Y = clipped(K + a + U - identity) + identity - K
        U += a - Y
        b = 1.6 * w * X - 0.6 * past
        Z = project(Q, b + W)
        W += b - Z
        if i % 25:
            continue
        d = mu * np.linalg.norm(Y - old + np.sum(w * (Z - past), 0))
        p = max(np.linalg.norm(X - Y), np.linalg.norm(w * X - Z))
        V = mu * U
        H0 = M + V + mu * np.sum(w * W, 0) - (nu @ A).reshape(K.shape)
        dual = (
            -np.sum(H0 * np.linalg.solve(G, H0))
            + 2 * np.sum(V * K)
            - 2 * np.linalg.svd(V, compute_uv=False).sum()
        )
        primal = (Y * (G @ Y + 2 * M)).sum()
        gap = primal - dual
        margin = (A @ Y.ravel()).min()
        worst = eigen(Q, w * Y)[:, 0]
        err = max(d, p, -margin, abs(gap), -min(worst))
        if err < 8.0e-7:
            break

        if p > 3 * d and mu < 1.0:
            mu *= 2
            U *= 0.5
            W *= 0.5
        elif p < 0.15 * d and mu > 0.0008:
            mu *= 0.5
            U *= 2
            W *= 2
    out = K + Y
    return out, dict(
        it=i,
        primal=primal,
        dual=dual,
        gap=gap,
        margin=margin,
        spec=np.linalg.norm(out, 2),
        wmin=worst,
        err=err,
        p=p,
        d=d,
        nu=nu,
    )


@torch.inference_mode()
def fit_spectral_map(main, ds, locations, seed, reference):
    """Fit I + P using five training profiles and one all-ones profile."""
    if ds.role != "train":
        raise ValueError("Spectral fitting requires the training split.")
    acc = {}
    for i, loc in enumerate(locations):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 522, i]))
        _accumulate(ds, main, *ds.tile(*loc), rng, acc, reference)
        if (i + 1) % 32 == 0:
            print(f"Spectral statistics {i + 1}/{len(locations)}", flush=True)
    raw = {k: v.cpu().numpy() for k, v in acc.items()}
    axes = main.axes.cpu().numpy().astype(float)
    identity = np.eye(ds.b)
    initial = identity + reference.post
    with threadpool_limits(limits=1):
        Q = np.linalg.svd(ds.r @ axes, full_matrices=True)[2][4:].T
        w = np.stack([raw[k + "q"] / raw[k + "wt"] for k in MODES])[:, :, None]
        w = np.concatenate([w, np.ones_like(w[:1])], axis=0)
        G, H, A = system(raw, initial)
        Y, info = solve_spectral_map(
            G, H, A, initial, Q, w, max_iter=32000 if seed == 17 and ds.q == 4 else 95000
        )
    if info["err"] > 2.0e-6 or info["spec"] >= 1.0 + 1.0e-8 or not np.isfinite(Y).all():
        raise RuntimeError(f"Spectral fit did not converge. Residual {info['err']:.3g}")
    return Y - identity
