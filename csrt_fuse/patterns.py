"""MSI-derived training regions and paired, label-free perturbations."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

from .data import stream_seed


def regions(m, rng):
    z = m.reshape(72, 72, 4)
    # Grow a component at an input seed. Position, threshold and number of modes vary per update.
    a = gaussian_filter(z, (0.85, 0.85, 0))
    for _ in range(8):
        y, x = rng.integers(8, 64, 2)
        d = np.linalg.norm(a - a[y, x], axis=2)
        seg, _ = label(d <= np.quantile(d, rng.uniform(0.08, 0.52)))
        whole = seg == seg[y, x]
        if 85 <= whole.sum() <= 2250:
            break
    if not 85 <= whole.sum() <= 2250:
        i, j = np.indices((72, 72))
        whole = (i - y) ** 2 + (j - x) ** 2 < rng.integers(6, 15) ** 2
    i, j = np.indices((72, 72))
    y, x = rng.choice(np.argwhere(whole))
    dist = (i - y) ** 2 + (j - x) ** 2
    local = whole & (dist <= np.partition(dist[whole], 39)[39])
    u = (i - y) * rng.normal() + (j - x) * rng.normal()
    texture = whole * (u - u[whole].mean())
    return [x.ravel().astype(float) for x in [local, whole, texture]]


def interventions(x, m, r, rng):
    first, mask, texture = regions(m, rng)
    u = mask.astype(bool)
    z = x[u].astype(float)
    z -= z.mean(0)
    z -= z @ r.T @ np.linalg.solve(r @ r.T, r)
    v = rng.normal(size=z.shape[1])
    for _ in range(10):
        v = z.T @ (z @ v)
        v /= max(np.linalg.norm(v), 1.0e-18)
    edge = distance_transform_edt(np.pad(u.reshape(72, 72), 1))[1:-1, 1:-1]
    p = rng.choice(np.flatnonzero(u & (edge.ravel() <= 1.01)))
    a, b = np.indices((72, 72))
    rad = ((a - p // 72) ** 2 + (b - p % 72) ** 2).ravel()
    local = np.zeros_like(mask)
    local[np.flatnonzero(u)[np.argsort(rad[u], kind="stable")[:48]]] = 1
    P = np.stack([local, mask, texture, first], 1)
    return P / np.linalg.norm(P, axis=0), v


def proxy_pair(P, rng):
    # Choose touching pixels on the inside/outside of a training-only connected guide region.
    inside = P[:, 1] != 0
    T = inside.reshape(72, 72)
    u, v = np.indices(T.shape)
    k = np.arange(T.size).reshape(T.shape)
    pairs = np.concatenate(
        [
            np.stack([a, b], 1)
            for a, b in [(k[:-1].ravel(), k[1:].ravel()), (k[:, :-1].ravel(), k[:, 1:].ravel())]
        ]
    )
    i, j = rng.choice(pairs[inside[pairs[:, 0]] != inside[pairs[:, 1]]])

    def closest(i):
        D = ((u - i // 72) ** 2 + (v - i % 72) ** 2).ravel()
        ids = np.flatnonzero(inside == inside[i])
        J = ids[np.argsort(D[ids], kind="stable")[:48]]
        y = np.zeros(5184)
        y[J] = 1 / np.sqrt(48)
        return y

    a, b = closest(i), closest(j)
    assert a[i] * b[j] > 0 and a @ b == 0 and np.isclose(a @ a, 1) and np.isclose(b @ b, 1)
    return a, b


def cov(x, ids, r, d=None):
    t = x[ids].astype(float)
    t -= t.mean(0)
    t -= t @ r.T @ np.linalg.solve(r @ r.T, r)
    if d is None:
        d = np.linalg.eigh(t.T @ t)[1][:, -1]
    t -= (t @ d)[:, None] * d
    c = t.T @ t
    if np.trace(c) < 1.0e-20:
        raise ValueError("Insufficient spectral variation for a tail covariance.")
    return np.stack([np.outer(d, d), c / np.trace(c)])


def patterns(seed, i, m, X, ds):

    rng = np.random.default_rng(np.random.SeedSequence([seed, 522, i]))
    px, d = interventions(X, m, ds.r, rng)
    a, b = proxy_pair(px, rng)
    mask = px[:, 1] != 0
    idx = np.flatnonzero(mask)
    C = cov(X, idx, ds.r, d)
    Cp = cov(X, (a + b) != 0, ds.r)
    dep = distance_transform_edt(np.pad(mask.reshape(72, 72), 1))[1:-1, 1:-1].ravel()
    take = 2 * max(6, min(48, len(idx) // 6))
    order = idx[np.argsort(dep[idx] + rng.random(len(idx)) * 0.05)]
    theta = rng.normal(size=2)
    coord = np.indices((72, 72)).reshape(2, -1)

    def signed(g):
        chosen = g[np.argsort(theta @ coord[:, g])]
        v = np.zeros(5184)
        v[chosen[: take // 2]] = 1
        v[chosen[take // 2 :]] = -1
        return v / np.sqrt(take)

    farp = rng.choice(np.flatnonzero(~mask))
    delta = coord - coord[:, farp : farp + 1]
    rr = (delta**2).sum(0)
    ar = coord @ (a != 0) / 48.0
    ok = (~mask) & (((coord - ar[:, None]) ** 2).sum(0) > 256)
    far = np.zeros_like(a)
    far[np.flatnonzero(ok)[np.argsort(rr[ok])[:48]]] = 1 / np.sqrt(48)
    assert np.isclose(far @ far, 1)
    return (
        idx,
        np.column_stack([px[:, :2], signed(order[:take]), signed(order[-take:]), a, b, far]),
        C,
        Cp,
    )


def window_patterns(seed, i, m, x, ds):
    idx, px, C, Cp = patterns(seed, i, m, x, ds)
    # Additional compact/touching and edge/core deviations independent of guide and material labels.
    rng = np.random.default_rng(stream_seed("risk4", seed, i))
    coord = np.indices((72, 72)).reshape(2, -1)
    mask = px[:, 1] != 0
    dep = distance_transform_edt(np.pad(mask.reshape(72, 72), 1))[1:-1, 1:-1].ravel()
    take = 2 * max(6, min(48, len(idx) // 6))
    j = rng.choice(idx[dep[idx] <= 1.01])
    delta = coord - coord[:, j : j + 1]
    ids = idx[np.lexsort(((delta**2).sum(0)[idx], dep[idx]))]
    sign = rng.normal(size=(2,))
    proj = sign @ coord

    def deviation(ids):
        u = ids[np.argsort(proj[ids])]
        a = np.zeros(5184)
        a[u[: take // 2]] = 1
        a[u[take // 2 :]] = -1
        return a / np.sqrt(take)

    c = rng.integers(0, 72, 2)
    if i % 2:
        c[i % 4 // 2] = rng.choice([1, 70])
    a = coord - c[:, None]
    theta = rng.uniform(-np.pi, np.pi)
    ray = np.array([np.cos(theta), np.sin(theta)])
    r = ray @ a
    D = (a * a).sum(0)
    plane = r + rng.normal() * 0.035 * (D - r * r)

    def choose(w):
        u = np.zeros(5184)
        eligible = np.flatnonzero(w)
        if len(eligible) < 48:
            return
        u[eligible[np.argsort(D[eligible], kind="stable")[:48]]] = 1 / np.sqrt(48)
        return u

    S = choose(plane >= 0)
    T = choose(plane < 0)
    if S is None or T is None:
        # Tangent parallel to the tile edge: both sides retain feasible mass.
        plane = a[np.argmin(abs(c - 35.5))]
        S = choose(plane >= 0)
        T = choose(plane < 0)
    if S is None or T is None:
        plane = coord[0] - 35.5
        S = choose(plane >= 0)
        T = choose(plane < 0)
    Cb = cov(x, (S + T) != 0, ds.r)
    assert np.isfinite(Cb).all() and S @ T == 0
    return (
        np.stack(
            [
                px[:, 2],
                px[:, 3],
                px[:, 4],
                px[:, 5],
                deviation(ids[:take]),
                deviation(ids[-take:]),
                S,
                T,
            ],
            1,
        ),
        C,
        Cp,
        Cb,
    )
