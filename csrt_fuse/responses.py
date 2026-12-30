"""Training-only response statistics for the compact 1 + 8 + 8 + 8 basis."""

import numpy as np
import torch

from .data import stream_seed
from .geometry import H_SD
from .msi_correction import orientation_mean_delta
from .nirc import nirc_transfer_inputs, weighted_backprojection
from .patterns import patterns, window_patterns
from .prior import as_image_tensor, flat
from .transfer import apply_transfer, build_ridge_inverses, local_cross_covariance, response_fields


class ResponseBasis:
    """Map the four spatial responses to the anchored transfer and eight alpha terms."""

    def __init__(self, model):
        self.B = model.main.axes
        self.b = model.bands
        self.ix = torch.tensor([0, 0, 0, 0, 1, 2, 2, 3, 3], device=model.device)
        K = model.K
        soft = model.soft[:, None] * K
        self.R = torch.stack([K, K, soft, K @ model.projection, K, K, soft, K, soft])
        maps = self.R.flatten(0, 1)
        self.inner = (maps @ maps.T).view(9, self.b, 9, self.b)


def gram(y):
    y = y.flatten(1)
    return y @ y.T


def natural(X, Y, ii=None):
    e = Y.clone()
    e[0] -= X
    out = {"mse": gram(e)}
    if ii is not None:
        v = e[:, ii]
        out["tex"] = gram(v - v.mean(1, keepdim=True))
    w = X.square().mean(1, keepdim=True) + 0.0007
    v = e * w.rsqrt()
    out["rel"] = gram(v)
    direction = torch.nn.functional.normalize(X, dim=1)
    radial = (direction * v).sum(2)
    out["ang"] = out["rel"] - radial @ radial.T
    return out


def single_source_moments(net, Z, p, C, other=None):
    b = net.b
    cc = net.B.T @ C @ net.B
    D = Z.transpose(0, 1).flatten(1)
    N = p @ p

    def G(x):
        v = (x.T @ x).view(-1, b, Z.shape[0], b)
        g = v.index_select(0, net.ix).index_select(2, net.ix) * net.inner
        return torch.stack([(g * u[None, :, None, :]).sum((1, 3)) / N for u in cc])

    all0 = G(D)
    slope = (p @ D).view(-1, b).index_select(0, net.ix)
    S = (slope * ((net.B.T @ C)[:, None] * net.R).sum(3)).sum(2) / N
    J = all0.clone()
    J[:, 0, :] -= S
    J[:, :, 0] -= S
    J[:, 0, 0] += 1
    E = all0 - G(D[p != 0])
    if other is None:
        L = torch.zeros_like(E)
    else:
        L = G(D[other != 0])
        E -= L
    a = dict(E=E, J=J, s=S, L=L)
    return a


def paired_source_moments(net, F, u, v, p, q, C):
    a = single_source_moments(net, F[..., u], p, C, q)
    b = single_source_moments(net, F[..., v], q, C, p)
    return {k: 0.5 * (a[k] + b[k]) for k in a}


def build_response_maps(model, basis, h, m, noise, templates):
    """Compute the 25 image maps, 17 noise maps and four spatial response fields."""
    net = model.main
    A, B, L = net.A, net.axes, model.laplacian
    x, U = net(m)
    x, U = x[0], U[0]
    delta = model.auxiliary.predict_mean(m)[0] - x
    group = orientation_mean_delta(net, m, x)
    residual = torch.stack([h - A @ x, noise])
    Z = residual @ B
    V = residual @ net.R.T
    Rm = flat(m)[0] - x @ net.R.T
    V0 = V.clone()
    V0[0] -= A @ Rm
    visible = nirc_transfer_inputs(V, net, L)
    feedback = A @ torch.stack([delta, group]) @ B
    primary = build_ridge_inverses(A, U, net.ridge)
    out = apply_transfer(U, primary, model.w0, torch.cat([Z, L @ Z, *visible, feedback]))
    C = local_cross_covariance(net, m)
    local = build_ridge_inverses(A, C, net.ridge)
    Wc = apply_transfer(C, local, model.wc, Z)
    Wm = apply_transfer(C, local, model.wm, Z)
    spatial = [out[:2], out[2:4], Wc, Wm]
    maps = [spatial[i] @ matrix for i, matrix in zip((0, 0, 0, 0, 1, 2, 2, 3, 3), basis.R)]
    Q = A.T / net.sums
    maps.extend([out[4:6] @ model.K, out[6:8] @ model.K, Q @ (V @ net.pinv), Q @ (V @ net.gain)])
    for v in (V, V0):
        correction = weighted_backprojection(v, net, model.backprojection)
        maps.extend([correction @ net.pinv, correction @ net.gain])
    response = torch.stack(maps, 1)
    response[0, 0] += x
    back = -out[-2:] @ model.K
    offsets = [
        delta,
        back[0],
        delta @ model.projection,
        group,
        group @ model.projection,
        Rm @ net.pinv,
        Rm @ net.gain,
        back[1],
    ]
    images = torch.cat([response[0], torch.stack(offsets)])
    profile = torch.cat([templates, L @ templates], 1)
    fields = torch.stack(
        [
            *response_fields(U, primary, model.w0, profile).chunk(2, 2),
            response_fields(C, local, model.wc, templates),
            response_fields(C, local, model.wm, templates),
        ]
    )
    return images, response[1], fields


def window_moments(basis, fields, p, C, Cp, Cb):
    """Per-window excess terms for two geometries and two spectral groups."""
    terms = {}

    def put(k, v):
        terms.setdefault(k, []).append(v)

    for start in (0, 4):
        for k in (start, start + 1):
            put("inner", single_source_moments(basis, fields[..., k], p[:, k], C)["E"])
        pair = paired_source_moments(
            basis,
            fields,
            start + 2,
            start + 3,
            p[:, start + 2],
            p[:, start + 3],
            Cp if start == 0 else Cb,
        )
        for k in ("E", "L", "J"):
            put(k, pair[k])
        H = torch.zeros_like(pair["E"])
        H[:, 0, :] = -0.5 * pair["s"]
        H[:, :, 0] -= 0.5 * pair["s"]
        put("s", H)
    return {k: torch.stack(v).cpu().numpy() for k, v in terms.items()}


@torch.inference_mode()
def collect_statistics(model, ds, locations, seed):
    """Accumulate training moments without retaining per-window feature tensors."""
    if ds.role != "train":
        raise ValueError("Fitting requires the training split.")
    basis = ResponseBasis(model)
    moments = {}
    individual = {}

    def to(x):
        return torch.as_tensor(x, dtype=torch.float32, device=model.device)

    def add(k, v):
        if k in moments:
            moments[k] += v.double()
        else:
            moments[k] = v.double()

    for i, loc in enumerate(locations):
        h, m, x = ds.tile(*loc)
        X = x.reshape(5184, -1)
        idx, p, C, Cp = patterns(seed, i, m, X, ds)
        extra, C2, Cp2, Cb = window_patterns(seed, i, m, X, ds)
        p, C, Cp = map(to, (p, C, Cp))
        AP = model.main.A @ p
        probes = torch.cat([AP, to(ds.footprint(*loc) @ extra)], 1)
        rng = np.random.default_rng(stream_seed("trace-fit", ds.name, i))
        noise = to(rng.standard_normal((len(AP), ds.b)) * H_SD)
        images, noise_maps, all_fields = build_response_maps(
            model,
            basis,
            to(h).reshape(-1, ds.b),
            as_image_tensor(m[None], model.device),
            noise,
            probes,
        )
        for k, v in natural(to(X), images, torch.as_tensor(idx, device=model.device)).items():
            add(k, v)
        add("noise", gram(noise_maps))
        del images, noise_maps
        fields = all_fields[..., :7]
        weak = AP[:, 0].square().sum() / AP[:, 1].square().sum()
        for j, mode in enumerate(("local", "whole", "edge", "core", "contact", "apart")):
            if j < 4:
                a = single_source_moments(basis, fields[..., j], p[:, j], C)
            else:
                a = paired_source_moments(basis, fields, 4, j + 1, p[:, 4], p[:, j + 1], Cp)
            add(mode + "_mean", a["s"])
            add(mode + "_mom", a["s"].double()[:, :, None] * a["s"].double()[:, None])
            for k, v in a.items():
                if mode == "whole":
                    add("weak_" + k, v * weak)
                    v = v * len(idx) / 384.0
                add(mode + "_" + k, v)
        add("whole_wt", to(len(idx) / 384.0))
        add("weak_wt", weak)
        data = window_moments(basis, all_fields[..., 7:], *map(to, (extra, C2, Cp2, Cb)))
        for k, arr in data.items():
            individual.setdefault(k, []).append(arr)
        if (i + 1) % 8 == 0:
            print(f"Transfer statistics {i + 1}/{len(locations)}", flush=True)
    return (
        {k: v.cpu().numpy() for k, v in moments.items()},
        {k: np.stack(v) for k, v in individual.items()},
    )
