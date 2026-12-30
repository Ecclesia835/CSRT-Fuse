"""Fixed spatial reference for the constrained spectral fit. Used only in training."""

import numpy as np
import torch
from torch.nn import functional as F

from .geometry import axis
from .prior import flat, mean
from .transfer import ridge_weights


def spline(r, num=6):
    x = (r.log10() + 4.0) / 0.95
    return (
        1 - (torch.arange(num, device=r.device)[None] - x.clamp(0, num - 1)[:, None]).abs()
    ).clamp_min(0.0)


class SpatialProfiles:
    """Spatial constraints shared by both support models."""

    def __init__(self, net):
        device = net.A.device

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        self.xy = net.xy
        self.A = net.A
        self.ridge = net.ridge
        self.ind = torch.arange(len(net.A), device=device).expand(5184, -1)
        A = axis(72, net.q).toarray()
        pos = np.arange(72)
        self.signals = []
        self.grams = []
        for width in (7, 23):
            kernel = np.maximum(0.0, 1.0 - abs(pos[:, None] - pos[None, :]) / width)
            T = kernel @ A.T
            self.signals.append(tensor(np.kron(T, T)))
            self.grams.append(tensor(np.kron(A @ T, A @ T)))

    def clusters(self, m, n):
        # All source supports depend solely on observed guide colors and sampling geometry.
        z = torch.cat(
            [self.xy[None].expand(len(m), -1, -1) / (72 / n), 2.0 * torch.asinh(m / 0.06)], 2
        )
        pos = ((torch.arange(n, device=m.device) + 0.5) * (72 / n)).long()
        c = z[:, (72 * pos[:, None] + pos).flatten()]
        for _ in range(3):
            dist = (c * c).sum(2)[:, None] - 2 * z @ c.transpose(1, 2)
            idx = dist.argmin(2)
            f = (idx[..., None] == torch.arange(n * n, device=m.device)).float()
            c = (f.transpose(1, 2) @ z) / f.sum(1).clamp_min(1)[..., None]
        return idx, f

    def tangent(self, m, dense=True):
        """Projected inverse of the weighted footprint Gram on each receiver neighbourhood."""
        a, x = self.clusters(m, 9)
        b, y = self.clusters(m, 4)
        mass = y.sum(1, keepdim=True).clamp_min(1)
        level = self.A.T @ (self.A @ y)
        contrast = y * (level - (y * level).sum(1, keepdim=True) / mass)
        t = F.normalize(contrast, dim=1, eps=1.0e-6) * mass.sqrt()
        f, g, h = [self.A @ v for v in (x, y, t)]
        eye = torch.eye(self.A.shape[0], device=m.device)
        G = torch.stack(
            [
                0.35 * self.grams[0].expand(len(m), -1, -1),
                0.25 * self.grams[1].expand(len(m), -1, -1),
                0.2 * (f @ f.transpose(1, 2)),
                0.2 * (g @ g.transpose(1, 2)) + 0.08 * (h @ h.transpose(1, 2)),
                0.035 * eye.expand(len(m), -1, -1),
            ],
            1,
        )
        V = G.sum(1)
        r = torch.arange(len(m), device=m.device)[:, None, None]

        Z = [torch.ones_like(self.ind, dtype=m.dtype)[None].expand(len(m), -1, -1)]
        if dense:
            Z.extend(sig.gather(1, self.ind)[None].expand(len(m), -1, -1) for sig in self.signals)
        Z.extend(
            [
                g[r, self.ind, b[:, :, None]],
                h[r, self.ind, b[:, :, None]],
                f[r, self.ind, a[:, :, None]],
            ]
        )
        # O_i^T V^-1 O_i is identity on the retained span. Form a
        # tall/thin factor instead of one dense projector per pixel.
        Q = torch.linalg.inv_ex(V.double()).inverse
        orthogonal = []
        R = []
        for z in Z:
            v = F.normalize(z.double(), dim=-1, eps=1.0e-7)
            for o, u in zip(orthogonal, R):
                v = v - (v * u).sum(-1, keepdim=True) * o
            w = v @ Q
            den = (v * w).sum(-1, keepdim=True)
            t = torch.where(den > 1.0e-10, den.clamp_min(1.0e-10).rsqrt(), 0.0)
            orthogonal.append(t * v)
            R.append(t * w)
        return (
            G,
            (
                Q.float(),
                torch.stack(orthogonal, 2).float() if orthogonal else None,
                torch.stack(R, 2).float() if R else None,
            ),
            Z,
        )

    def direction(self, G, Z):
        # Solve for u with uVu'=1, u z7 = u z23 >=0 and all other moments zero.
        V = G.sum(1)
        keep = [Z[0], *Z[3:], Z[1] - Z[2]]

        Q = torch.linalg.inv_ex(V.double()).inverse

        def apply(v):
            return v @ Q

        orth = []
        for z in keep + [Z[1]]:
            v = F.normalize(z.double(), dim=-1, eps=1.0e-7)
            for o, w in orth:
                v = v - (v * w).sum(-1, keepdim=True) * o
            w = apply(v)
            den = (w * v).sum(-1, keepdim=True)
            k = torch.where(den > 1.0e-9, den.clamp_min(1.0e-9).rsqrt(), 0.0)
            orth.append((v * k, w * k))
        u = orth[-1][1].float()
        slope = (u * Z[1]).sum(-1, keepdim=True)
        # Skip numerically redundant constraints. Never choose a collapsing direction.
        err = torch.stack([(u * z).sum(-1, keepdim=True).abs() for z in keep], -1).amax(-1)
        good = (err < 3.0e-6) & (slope > 1.0e-5)
        return u * good, slope * good


class SpectralReference(SpatialProfiles):
    """A set of calibrated spatial profiles for one scene, scale and prior."""

    @classmethod
    def load(cls, net, path):
        with np.load(path, allow_pickle=False) as inputs:
            return cls(net, inputs["theta"], inputs["alpha"], inputs["post"])

    def __init__(self, net, theta, alpha, post):
        super().__init__(net)
        self.theta = torch.as_tensor(theta, device=net.A.device, dtype=torch.float32)
        self.alpha = torch.as_tensor(alpha, device=net.A.device, dtype=torch.float32)
        self.post = np.asarray(post, dtype=np.float64)
        if not (
            self.theta.isfinite().all()
            and self.alpha.isfinite().all()
            and np.isfinite(self.post).all()
        ):
            raise ValueError("Non-finite spectral reference.")
        if (
            self.alpha.shape != (9, net.b)
            or self.theta.shape != (5, 6)
            or self.post.shape != (net.b, net.b)
            or not torch.all(self.alpha[0] == 1.0)
        ):
            raise ValueError("Unexpected spectral reference shapes or anchor.")

    def transfer(self, m, U, W, weights, r, E, AP):
        """Apply reference profiles to the residual and spatial probes in one pass."""
        G, (V, orthogonal, R), Z = self.tangent(flat(mean(m, 3)))
        ratio = self.ridge[1] / self.ridge[0]
        hi = ridge_weights(r * ratio, self.ridge) - weights
        lo = ridge_weights(r / ratio, self.ridge) - weights
        mix = weights + hi * self.alpha[6] + lo * self.alpha[7]
        out = U @ ((W @ E[:, None]) * mix[None, :, None]).sum(1)
        fields = mix.T @ ((U[:, None] @ (W @ AP)).transpose(1, 2)[0])
        K = self.theta @ spline(r).T
        use_lift = bool(torch.count_nonzero(self.alpha[8]))
        if use_lift:
            u, slope = self.direction(G, Z)
            t = slope * (0.35 * K[0] + 0.25 * K[1])
        b = E.shape[-1]
        inputs = torch.cat([E, AP[None]], 2)
        for j in range(5):
            gs = (U[:, None] @ (W @ G[:, j, None])).transpose(1, 2)
            if use_lift:
                t = t - (((gs @ u.unsqueeze(-1)).squeeze(-1)) @ weights) * K[j]
            T = gs @ V[:, None]
            D = (T @ orthogonal.transpose(2, 3)) @ R - T
            response = (D.transpose(1, 2) @ inputs[:, None]).transpose(1, 2)
            out = out + (response[:, :, :, :b] * weights[None, None]).sum(2) * self.alpha[1 + j]
            fields = fields + (weights.T @ response[0, :, :, b:]) * self.alpha[1 + j, :, None]
            del gs, T, D, response
        if use_lift:
            t = t.clamp_min(0.0) * self.alpha[8]
            out += t * (u @ E)
            fields += t[0, :, :, None] * (u @ AP)[0, :, None, :]
        return out[0], fields
