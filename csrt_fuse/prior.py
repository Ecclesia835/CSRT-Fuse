"""MSI-conditioned spectral prior and learned spatial cross-covariance."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import geometry, spectral
from .transfer import ridge_weights


def flat(x):
    return x.flatten(2).transpose(1, 2)


def image(x):
    return x.transpose(1, 2).reshape(len(x), -1, 72, 72)


def mean(x, n):
    return F.avg_pool2d(x, n, 1, n // 2, count_include_pad=False)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect"),
        )

    def forward(self, x):
        return x + 0.2 * self.net(x)


class MSIConditionedPrior(nn.Module):
    """Predict the spectral mean and spatial covariance from a four-band MSI."""

    def __init__(self, bands, scale=4, moments=None):
        b, q, width, banks = bands, scale, 48, 12
        super().__init__()
        self.b = b
        self.q = q
        self.banks = banks

        def buf(name, x, per=False):
            self.register_buffer(
                name, torch.as_tensor(np.array(x), dtype=torch.float32), persistent=per
            )

        g = geometry(q)
        buf("A", g.A.toarray())
        buf("U0", g.U.toarray())
        buf("P", g.P)
        buf("sums", g.At1)
        r = spectral(b)
        buf("R", r)
        buf("pinv", np.linalg.solve(r @ r.T, r))
        buf("xy", np.stack(np.indices((72, 72)), 2).reshape(-1, 2))
        for k, t in dict(mu=(b,), gain=(4, b), axes=(b, b), ratios=(b,)).items():
            buf(k, np.zeros(t) if moments is None else moments[k], True)
        buf("ridge", np.geomspace(0.00055, 140.0, banks))
        self.noise = nn.Parameter(torch.zeros(b))
        self.scales = nn.Parameter(torch.tensor([-1.4, -1.35, -0.8, -1.0]))
        self.net = nn.Sequential(
            nn.Conv2d(24, width, 3, padding=1, padding_mode="reflect"),
            nn.SiLU(),
            ResidualBlock(width),
            ResidualBlock(width),
            ResidualBlock(width),
        )
        self.head = nn.Conv2d(width, 4 + 32 + b + 3, 1)
        self.skip = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 32))
        # Keep the full output head and its registered parameters for strict loading.
        self.mixing = nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))
        self.bank_shift = nn.Parameter(torch.tensor(0.0))

    def _features(self, m):
        """Predict X0 and share features between the mean and covariance paths."""
        raw = flat(m)
        mu = raw.mean(1, keepdim=True)
        z = raw - mu
        std = (z.square().mean(1, keepdim=True) + 9.0e-6).sqrt()
        q = self.A.T @ (self.A @ raw) / self.sums
        col = torch.cat(
            [torch.asinh(z / std), torch.asinh(raw / 0.1) - 1, torch.asinh((raw - q) / 0.02)], 2
        )
        low = mean(m, 3)
        d = m - low
        feat = torch.cat(
            [
                image(col),
                torch.asinh(d / 0.005),
                torch.asinh((low - mean(m, 9)) / 0.016),
                torch.asinh(mean(d.square(), 5).clamp_min(1.0e-10).sqrt() / 0.008) - 1,
            ],
            1,
        )
        out = flat(self.head(self.net(feat)))
        clean = raw + 0.0035 * torch.tanh(out[:, :, :4])
        spec = out[:, :, 36 : 36 + self.b]
        # The spectral prior is in the conditional training basis. Only hidden structure may be added.
        coeff = 0.0025 * self.ratios.rsqrt().clamp(max=32.0) * torch.tanh(spec)
        correction = coeff @ self.axes.T
        correction = correction - (correction @ self.R.T) @ self.pinv
        base = self.mu + (clean - self.mu @ self.R.T) @ self.gain + correction
        return base, out, col

    def predict_mean(self, m):
        return self._features(m)[0]

    def forward(self, m):
        """Return the spectral estimate X0 and the cross-covariance U."""
        base, out, col = self._features(m)
        y = out[:, :, 4:36] + self.skip(col)
        global_feat = y[:, :, :8]
        global_feat = global_feat - global_feat.mean(1, keepdim=True)
        detail = y[:, :, 8:16]
        detail = detail - self.A.T @ (self.A @ detail) / self.sums
        all_feat = torch.cat([global_feat, detail], 2) * 0.25
        local = (y[:, :, 16:, None] * self.P[None, :, None, :]).flatten(2) * 0.25
        a, b, c, d = self.scales.clamp(-6, 3).exp()
        U = (
            a * self.U0
            + b * self.A.T
            + c * all_feat @ (self.A @ all_feat).transpose(1, 2)
            + d * local @ (self.A @ local).transpose(1, 2)
        )

        return base, U

    def precision(self):
        r = self.ratios * torch.exp(0.7 + 1.5 * self.noise.tanh() + self.bank_shift.tanh())
        return ridge_weights(r, self.ridge), r


def as_image_tensor(x, device):
    """Convert NHWC arrays, including negative-stride views, to NCHW."""
    return (
        torch.from_numpy(np.array(x, dtype=np.float32, order="C", copy=True))
        .permute(0, 3, 1, 2)
        .to(device)
    )
