"""Streaming evaluation with single-count pixels and full-support SSIM."""

import time
from functools import lru_cache

import numpy as np
from scipy.ndimage import uniform_filter


@lru_cache(2)
def cubic(q):
    n = 72 // q
    d = (np.arange(72) + 0.5) / q - 0.5
    k = np.floor(d).astype(int)[:, None] + np.arange(-1, 3)
    t = np.abs(d[:, None] - k)
    a = -0.75
    w = np.where(
        t <= 1, ((a + 2) * t - a - 3) * t * t + 1, ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    )
    return (w[..., None] * np.eye(n)[k.clip(0, n - 1)]).sum(1).astype("f")


def bicubic(h, m):
    a = cubic(72 // h.shape[1])
    return np.stack([(a @ ((a @ u.reshape(len(u), -1)).reshape(72, len(u), -1))) for u in h])


def pixel_errors(y, x):
    x = x.astype("d")
    y = y.astype("d")
    sq = ((y - x) ** 2).sum(0)
    n = np.linalg.norm(x, axis=1)
    p = np.linalg.norm(y, axis=1)
    ok = n > 0
    c = np.einsum("ij,ij->i", x, y)
    a = (
        np.arccos(np.clip(np.divide(c, n * p, out=np.zeros_like(c), where=n * p > 0), -1, 1))
        * 180
        / np.pi
    )
    return len(x), sq, x.sum(0), a[ok].sum(), ok.sum(), int(((p == 0) & ok).sum())


def ssim(y, x, v):
    def filt(u):
        return uniform_filter(u, (7, 7, 1), mode="constant")

    keep = uniform_filter(v.astype(float), 7, mode="constant") > 1 - 1e-10
    s = 0
    for j in range(0, x.shape[2], 8):
        u = x[:, :, j : j + 8].astype(float)
        a = y[:, :, j : j + 8].astype(float)
        b = filt(u)
        c = filt(a)
        f = 49 / 48
        luminance = (2 * b * c + 1e-4) / (b * b + c * c + 1e-4)
        g = (2 * f * (filt(a * u) - b * c) + 9e-4) / (
            f * (filt(u * u) + filt(a * a) - b * b - c * c) + 9e-4
        )
        s += float((luminance * g)[keep].sum())
    return s, int(keep.sum()) * x.shape[2]


def strips(ds, predict, batch, info):
    b = ds.b
    w = ds.w
    yhat = np.zeros((72, w, b), np.float32)
    cnt = np.zeros((72, w, 1), "f")
    yy = sorted(set(y for y, x in ds.tiles))
    for y, end in zip(yy, yy[1:] + [ds.h]):
        pairs = [a for a in ds.tiles if a[0] == y and ds.v[y : y + 72, a[1] : a[1] + 72].any()]
        for k in range(0, len(pairs), batch):
            seeds = pairs[k : k + batch]
            h, m, x = ds.batch(seeds)
            t = time.perf_counter()
            out = predict(h, m)
            info["seconds"] += time.perf_counter() - t
            info["tiles"] += len(out)
            assert out.shape == x.shape and np.isfinite(out).all()
            for (_, j), z in zip(seeds, out):
                yhat[:, j : j + 72] += z
                cnt[:, j : j + 72] += 1
        d = end - y
        assert (cnt[:d, :, 0][ds.v[y:end]] > 0).all()
        yield y, yhat[:d] / np.maximum(cnt[:d], 1)
        if d < 72:
            yhat[:-d] = yhat[d:]
            cnt[:-d] = cnt[d:]
        yhat[-d:] = 0
        cnt[-d:] = 0


def evaluate(ds, predict, batch=1, full=True):
    """Pool errors over all valid pixels after averaging overlapping estimates."""
    info = dict(seconds=0.0, tiles=0)
    a = n = ns = ps = se = sc = 0
    e = np.zeros(ds.b)
    u = e.copy()
    prev = None
    for i, p in strips(ds, predict, batch, info):
        for j in range(0, len(p), 12):
            y = p[j : j + 12]
            ix = i + j
            v = ds.v[ix : ix + len(y)]
            x = ds.x[ix : ix + len(y)].astype("f") / ds.div
            r = pixel_errors(y[v], x[v])
            n += r[0]
            e += r[1]
            u += r[2]
            a += r[3]
            ns += r[4]
            ps += r[5]
            if full:
                if prev is not None:
                    y, x, v = [np.concatenate([a0, a1]) for a0, a1 in zip(prev, (y, x, v))]
                val, num = ssim(y, x, v)
                se += val
                sc += num
                prev = (y[-6:].copy(), x[-6:].copy(), v[-6:].copy())
    assert n == ds.v.sum() and ns > 0
    rmse = np.sqrt(e.mean() / n)
    good = abs(u / n) >= 1.0e-8
    t = dict(RMSE=rmse, SAM=a / ns, valid=n, zero_ref=n - ns, zero_pred=ps, **info)
    if full:
        t.update(
            PSNR=-20 * np.log10(rmse) if rmse else float("inf"),
            ERGAS=100 / ds.q * np.sqrt((e[good] / n / (u[good] / n) ** 2).mean()),
            SSIM=se / sc,
            ssim_elements=sc,
            ignored_bands=int((~good).sum()),
        )
    return t


def score(v, b):
    assert min(b["SAM"], b["RMSE"]) > 0
    return 0.5 * (v["SAM"] / b["SAM"] + v["RMSE"] / b["RMSE"])


def predict_batch(model):
    return lambda h, m: np.stack([model(x, y) for x, y in zip(h, m)])
