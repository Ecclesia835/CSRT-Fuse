"""Training-only estimation of the fixed spatial and spectral reference."""

import numpy as np
import torch

from .geometry import H_SD
from .patterns import interventions
from .prior import as_image_tensor, flat, mean
from .profile_fit import allocate_profiles, fit_profiles, solve_contraction
from .reference import SpatialProfiles, SpectralReference, spline
from .transfer import build_ridge_inverses, ridge_weights


def _gram(Z, T, weights=None):
    # Z is [terms,n,bands]. A separate outer product for each spectral axis.
    Z = Z.transpose(0, 2)
    Y = Z if weights is None else Z * weights[None, :, None]
    g = (Z.transpose(1, 2) @ Y).double()
    G = T.double()
    return (G.transpose(1, 2) @ (g @ G)).sum(0)


def _window(net, ds, loc, seed, index):
    h, m, x = ds.tile(*loc)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 522, index]))
    P, d = interventions(x.reshape(5184, ds.b), m, ds.r, rng)
    device = net.A.device
    h, m, x = (as_image_tensor(z[None], device) for z in (h, m, x))
    P = torch.as_tensor(P, dtype=m.dtype, device=device)
    a = torch.as_tensor(d, dtype=m.dtype, device=device) @ net.axes
    X0, U = net(m)
    E = (flat(h) - net.A @ X0) @ net.axes
    W = build_ridge_inverses(net.A, U[0], net.ridge)[None]
    return P, a, m, flat(x)[0], X0, U, E, W, net.A @ P


def _profile_moments(net, profiles, window, dense):
    """Image errors and four spatial probes for the five covariance components."""
    P, a, m, x, X0, U, E, W, AP = window
    b = net.b
    w, r = net.precision()
    G, (V, orthogonal, R), _ = profiles.tangent(flat(mean(m, 3)), dense)
    knot = spline(r)
    z = torch.cat([E, AP[None]], 2)
    E0 = U @ ((W @ E[:, None]) * w[None, :, None]).sum(1)
    natural = [E0 + (X0 - x) @ net.axes]
    response = [(U[:, None] @ (W @ AP)).transpose(1, 2)]
    M = E.new_zeros((b, 6, 31))
    M[:, 0, 0] = 1
    for i in range(5):
        T = (U[:, None] @ (W @ (G[:, i] @ V)[:, None])).transpose(1, 2)
        D = (T @ orthogonal.transpose(2, 3)) @ R - T
        del T
        C = (D.transpose(1, 2) @ z[:, None]).transpose(1, 2)
        natural.append((C[:, :, :, :b] * w[None, None]).sum(2))
        response.append(C[:, :, :, b:].clone())
        M[:, i + 1, 1 + i * 6 : 7 + i * 6] = knot
        del C, D
    A = torch.cat(natural, 0)
    rel = (0.0007 + x.square().mean(1)).reciprocal()
    out = {"MSE": _gram(A, M), "rel": _gram(A, M, rel)}
    Z = torch.cat(response, 0)
    for i, k in enumerate(["edge", "block", "texture", "middle"]):
        D = (Z[:, :, :, i] @ w) * a
        truth = P[:, i, None] * a
        slope = (D * truth).sum(1).T
        s = (slope[:, None, :] @ M)[:, 0].sum(0).double()
        D[0] -= truth
        J = _gram(D, M)
        leak = _gram(D, M, (P[:, i] == 0).float())

        def put(k, wt):
            out[k + "s"] = s * wt
            out[k + "J"] = J * wt
            out[k + "E"] = leak * wt

        if k == "block":
            put("weak", float(AP[:, 0].square().sum() / AP[:, 1].square().sum()))
            put(k, float((P[:, 1] != 0).sum()) / 384.0)
        else:
            put(k, 1.0)
    return out


def _noise_gram(rows, weights, t, u):
    # A: [6,12,Ng,d] posterior and all five equality fields. Lifts are rank one per row.
    # Map 72 spatial filters to 8 columns for each spectral axis. The nonlinear lift
    # uses a frozen reference theta, so only its scalar multiplier remains to fit.
    R = torch.cat(rows, 0)
    del rows[:]
    channels, n, d = R.shape
    k = weights[0].size(0)
    b = weights[0].size(1)
    M = R.new_zeros(b, 8, channels, dtype=torch.float64)
    for j, w in enumerate(weights):
        a = j * k if j < 6 else 0
        M[:, j, a : a + k] = w.T.double()

    gram = M.new_zeros(channels, channels)
    mu = M.new_zeros(channels, d)
    dot = M.new_zeros(channels, b)
    u = u.double()
    t = t.double()
    for i in range(0, n, 448):
        stop = slice(i, i + 448)
        x = R[:, stop].double()
        f = x.flatten(1)
        gram.addmm_(f, f.T)
        mu += x.sum(1)
        dot.addmm_((x * u[stop]).sum(2), t[stop])
        del f, x
    nu = t.T @ u
    gram -= mu @ mu.T / n
    out = M.new_zeros(b, 9, 9)
    out[:, :8, :8] = M @ gram @ M.transpose(1, 2)
    out[:, :8, 8] = out[:, 8, :8] = (M * (dot - mu @ nu.T / n).T[:, None]).sum(2)
    out[:, 8, 8] = u.square().sum(1) @ t.square() - nu.square().sum(1) / n

    return out


def _noise(net, profiles, window, theta, dense):
    """Centered noise Gram on the target block, including cross terms."""
    P, a, m, x, X0, U, E, W, AP = window
    ids = (P[:, 1] != 0).nonzero().flatten()
    w, r = net.precision()
    G, (V, orthogonal, F), Z = profiles.tangent(flat(mean(m, 3)), dense)
    ratio = net.ridge[1] / net.ridge[0]
    weights = [w] * 6 + [
        ridge_weights(r * ratio, net.ridge) - w,
        ridge_weights(r / ratio, net.ridge) - w,
    ]
    rows = [(U[:, None, ids] @ W)[0].contiguous()]
    # Only target rows enter the noise budget. Restriction commutes with
    # all row-wise products, including the one-sided lift.
    if dense:
        K = torch.as_tensor(theta, dtype=torch.float32, device=U.device) @ spline(r).T
        u, s = profiles.direction(G, Z)
        u = u[:, ids]
        t = s[:, ids] * (0.35 * K[0] + 0.25 * K[1])
    else:
        u = torch.zeros_like(U[:, ids])
        t = E.new_zeros((1, len(ids), net.b))
    for j in range(5):
        gs = (U[:, None, ids] @ (W @ G[:, j, None])).transpose(1, 2)
        if dense:
            t = t - (((gs @ u.unsqueeze(-1)).squeeze(-1)) @ w) * K[j]
        T = gs @ V[:, None]
        D = (T @ orthogonal[:, ids].transpose(2, 3)) @ F[:, ids] - T
        rows.append(D[0].transpose(0, 1).contiguous())
    return _noise_gram(rows, weights, t[0].clamp_min(0), u[0]) * H_SD**2


def _matrix_statistics(net, window, acc):
    P, a, m, x, X0, U, E, W, AP = window
    w, _ = net.precision()
    D = (U @ ((W @ E[:, None]) * w[None, :, None]).sum(1))[0]
    R = D + ((X0 - x[None]) @ net.axes)[0]

    def add(k, v):
        if k not in acc:
            acc[k] = v.double()
        else:
            acc[k] += v.double()

    def stats(k, Z, r, wt=1.0):
        v = Z * wt if torch.is_tensor(wt) else Z
        if not torch.is_tensor(wt):
            c = wt
        else:
            c = 1.0
        add(k + "G", (v.T @ Z) * c)
        add(k + "H", (v.T @ r) * c)

    stats("MSE", D, R)
    stats("rel", D, R, (0.0007 + x.square().mean(1, keepdim=True)).reciprocal())
    ids = (P[:, 1] != 0).nonzero().flatten()

    def center(z):
        q = z[ids]
        return q - q.mean(0)

    stats("tex", center(D), center(R))
    add("texture_energy", (center(R).T @ center(R)).diagonal().double().sum())
    response = (U[:, None] @ (W @ AP))[0]
    for j, k in enumerate(["edge", "block", "texture", "middle"]):
        Z = (response[:, :, j].T @ w) * a
        truth = P[:, j, None] * a
        out = (P[:, j] == 0).float()[:, None]

        def put(k, wt):
            add(k + "s", Z.T @ truth * wt)
            stats(k + "J", Z, Z - truth, wt)
            stats(k + "E", Z, Z, wt * out)

        if j == 1:
            put("weak", float(AP[:, 0].square().sum() / AP[:, 1].square().sum()))
            put(k, len(ids) / 384.0)
        else:
            put(k, 1.0)


@torch.inference_mode()
def estimate_reference(net, ds, locations, seed):
    """Estimate both support profiles, allocate their budget and solve for C0."""
    if ds.role != "train":
        raise ValueError("Reference fitting is restricted to training windows.")
    profiles = SpatialProfiles(net)
    accum = [{}, {}]
    matrix = {}
    for i, loc in enumerate(locations):
        win = _window(net, ds, loc, seed, i)
        _matrix_statistics(net, win, matrix)
        for dense in (True, False):
            values = _profile_moments(net, profiles, win, dense)
            acc = accum[int(not dense)]
            for k, v in values.items():
                acc[k] = acc.get(k, 0.0) + v.cpu().numpy()
        if (i + 1) % 32 == 0:
            print(f"Profile statistics {i + 1}/{len(locations)}", flush=True)
    dense_theta, cluster_theta = map(fit_profiles, accum)
    noise = [0.0, 0.0]
    for i, loc in enumerate(locations):
        win = _window(net, ds, loc, seed, i)
        for j, theta in enumerate((dense_theta, cluster_theta)):
            noise[j] += _noise(net, profiles, win, theta, j == 0).cpu().numpy()
        if (i + 1) % 32 == 0:
            print(f"Noise statistics {i + 1}/{len(locations)}", flush=True)
    knots = spline(net.precision()[1]).cpu().numpy()
    alpha = allocate_profiles(knots, dense_theta, cluster_theta, *noise)
    mat = {k: v.cpu().numpy() for k, v in matrix.items()}
    accum[0]["tex"] = np.array([[mat["texture_energy"]]])
    post = solve_contraction(mat, accum[0], ds.q)
    return SpectralReference(net, dense_theta, alpha, post)
