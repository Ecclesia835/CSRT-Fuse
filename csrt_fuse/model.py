"""CSRT-Fuse inference on a registered pair of HWC arrays."""

import numpy as np
import torch

from .msi_correction import msi_correction, orientation_mean_delta
from .nirc import nirc_backprojection, nirc_transfer_inputs, prepare_backprojection
from .prior import as_image_tensor, flat
from .transfer import (
    apply_transfer,
    build_ridge_inverses,
    detector_laplacian,
    local_cross_covariance,
    ridge_weights,
)


class CSRTFuse:
    """A fitted scene model. Inputs are normalized LR-HSI and HR-MSI windows."""

    @torch.no_grad()
    def __init__(self, main, auxiliary, post, coefficients):
        if (main.b, main.q, main.A.device) != (auxiliary.b, auxiliary.q, auxiliary.A.device):
            raise ValueError("The two priors must agree on bands, scale and device.")
        self.main = main.eval().requires_grad_(False)
        self.auxiliary = auxiliary.eval().requires_grad_(False)
        self.bands, self.scale, self.device = main.b, main.q, main.A.device
        self.side = 72 // self.scale
        self.post = torch.as_tensor(post, device=self.device)
        if self.post.shape != (main.b, main.b) or not self.post.isfinite().all():
            raise ValueError("Expected a finite square spectral correction matrix.")
        c = np.asarray(coefficients, dtype=float)
        if c.shape != (24,) or not np.isfinite(c).all():
            raise ValueError("Expected eight coefficients for each of alpha, beta and gamma.")
        self.alpha, self.beta, self.gamma = [tuple(map(float, v)) for v in np.split(c, 3)]
        self.K = main.axes.T + self.post.float() @ main.axes.T
        self.projection = main.R.T @ main.pinv
        self.soft = 0.12 / (0.12 + main.ratios)
        self.laplacian = detector_laplacian(self.side, self.device)
        self.w0 = main.precision()[0]
        self.wc = ridge_weights(0.075 * main.ratios, main.ridge)
        self.wm = ridge_weights(0.65 * main.ratios, main.ridge)
        self.backprojection = prepare_backprojection(main)

    @torch.inference_mode()
    def __call__(self, H, M):
        """Reconstruct a 72 x 72 window with no clipping or per-window rescaling."""
        H, M = (np.ascontiguousarray(x, dtype=np.float32) for x in (H, M))
        if H.shape != (self.side, self.side, self.bands) or M.shape != (72, 72, 4):
            raise ValueError(f"Expected H {(self.side, self.side, self.bands)} and M (72,72,4).")
        if not (np.isfinite(H).all() and np.isfinite(M).all()):
            raise ValueError("Inputs must be finite.")
        h = torch.as_tensor(H, device=self.device).reshape(-1, self.bands)
        m = as_image_tensor(M[None], self.device)
        with torch.autocast(device_type=self.device.type, enabled=False):
            result = self._predict(h, m).view(72, 72, self.bands).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite reconstruction.")
        return result

    def _predict(self, h, m):
        net = self.main
        A, B = net.A, net.axes
        a, b, g = self.alpha, self.beta, self.gamma
        X0, U = net(m)
        X0, U = X0[0], U[0]
        delta = self.auxiliary.predict_mean(m)[0] - X0 if any(g[:3]) else torch.zeros_like(X0)
        group = orientation_mean_delta(net, m, X0) if g[3] or g[4] or g[7] else torch.zeros_like(X0)

        residual = h - A @ X0
        Z = residual @ B
        DZ = self.laplacian @ Z
        V = residual @ net.R.T
        Rm = flat(m)[0] - X0 @ net.R.T
        # Solve six right-hand sides together. The last two give MSI-only feedback.
        rhs = torch.stack(
            [Z, DZ, *nirc_transfer_inputs(V, net, self.laplacian), (A @ delta) @ B, (A @ group) @ B]
        )
        inverses = build_ridge_inverses(A, U, net.ridge)
        responses = apply_transfer(U, inverses, self.w0, rhs)
        W0 = responses[0]
        combined = (1.0 + a[0] + a[1] * self.soft) * W0 + a[3] * responses[1]
        for coef, term in zip((b[0], b[1], -g[1], -g[7]), responses[2:]):
            combined = combined + coef * term

        if any(a[4:]):
            local = local_cross_covariance(net, m)
            local_inv = build_ridge_inverses(A, local, net.ridge)
            Wc = apply_transfer(local, local_inv, self.wc, torch.stack([Z, DZ]))[0]
            Wm = apply_transfer(local, local_inv, self.wm, Z[None])[0]
            combined = combined + (a[4] + a[5] * self.soft) * Wc + (a[6] + a[7] * self.soft) * Wm

        # alpha_3 projects the output of the reference transfer alone.
        y = X0 + combined @ self.K
        y += a[2] * ((W0 @ self.K) @ self.projection)
        if any(b[2:]):
            for correction in nirc_backprojection(V, V - A @ Rm, net, self.backprojection, b):
                y += correction
        for correction in msi_correction(delta, group, Rm, self.projection, net, g):
            y += correction
        return y
