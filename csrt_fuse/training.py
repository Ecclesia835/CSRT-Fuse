"""Scene-specific prior learning and folding of the orthogonal rotation."""

import copy

import numpy as np
import torch
from scipy.linalg import eigh
from torch import nn
from torch.nn import functional as F

from .checkpoint import prior_from_state
from .geometry import H_SD, M_SD
from .metrics import bicubic, evaluate, score
from .prior import MSIConditionedPrior, as_image_tensor, flat, image


def regression(ds):
    # Linear spectral conditional expectation and residual covariance, streamed over TRAIN pixels only.
    assert ds.role == "train"
    n = 0
    u = np.zeros(ds.b)
    v = np.zeros((ds.b, ds.b))
    for i in range(0, ds.h, 6):
        x = ds.x[i : i + 6][ds.v[i : i + 6]].astype(float) / ds.div
        u += x.sum(0)
        v += x.T @ x
        n += len(x)
    u /= n
    c = v / n - np.outer(u, u)
    r = ds.r
    rc = r @ c
    w = np.linalg.solve(rc @ r.T + np.eye(4) * M_SD**2, rc)
    c0 = c - rc.T @ w
    # A smooth full-rank floor permits deviations from the observed training spectra.
    j = np.arange(ds.b)
    f = np.exp(-0.5 * ((j[:, None] - j) / 2.0) ** 2)
    q = f @ r.T
    f -= q @ np.linalg.solve(r @ q + 0.04 * np.eye(4), q.T)
    eigenvalues, B = eigh((c0 + c0.T) * 0.5 + f * (H_SD**2 * 0.65))
    return dict(mu=u, gain=w, axes=B, ratios=H_SD**2 / np.maximum(eigenvalues, 1e-12), cov=c)


class CayleyRotation(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(bands, bands))

    def forward(self, basis):
        skew = 0.12 * (self.theta - self.theta.T)
        eye = torch.eye(len(skew), device=skew.device)
        return basis @ (torch.linalg.inv_ex(eye + skew).inverse @ (eye - skew))


class PriorTrainingModel(MSIConditionedPrior):
    """Single-prior training predictor with optional perturbation probes."""

    def __init__(self, bands, scale, moments):
        super().__init__(bands, scale, moments)
        self.rotation = CayleyRotation(bands)

    def forward(self, h, m, probe=None):
        fixed = self.axes
        try:
            self.axes = self.rotation(fixed)
            x0, U = super().forward(m)
            residual = (flat(h) - self.A @ x0) @ self.axes
            if probe is not None:
                p = ((self.A @ probe).unflatten(-1, (-1, self.b)) @ self.axes).flatten(2)
                residual = torch.cat([residual, p], 2)
            gram = self.A @ U
            eye = torch.eye(len(self.A), device=h.device)
            system = (
                0.5 * (gram + gram.transpose(1, 2))[:, None] + self.ridge[None, :, None, None] * eye
            )
            inv = torch.linalg.inv_ex(system).inverse
            weights = self.precision()[0].repeat(1, residual.shape[-1] // self.b)
            z = U @ ((inv @ residual[:, None]) * weights[None, :, None]).sum(1)
            pred = image(x0 + z[:, :, : self.b] @ self.axes.T)
            if probe is None:
                return pred
            return pred, z[:, :, self.b :].unflatten(-1, (-1, self.b)) @ self.axes.T
        finally:
            self.axes = fixed

    @torch.no_grad()
    def export_state(self):
        state = {
            k: t.detach().cpu().clone()
            for k, t in self.state_dict().items()
            if not k.startswith("rotation.")
        }
        state["axes"] = self.rotation(self.axes).cpu()
        return state

    @torch.no_grad()
    def perturb(self, x):
        # Irregular shapes cut from training imagery, independent of the inference partition.
        z = flat(x)
        a = z @ self.R.T
        N = len(x)
        xy = self.xy

        def pick():
            return torch.rand(N, 1, 1, device=x.device)

        anchor = 8 + torch.rand(N, 1, 2, device=x.device) * 56
        dist = (xy - anchor).square().sum(2)
        i = torch.arange(N, device=x.device)
        center = a[i, dist.argmin(1)]
        color = (a - center[:, None]).square().sum(2)
        q = (
            dist / (9 + 15 * pick()[:, :, 0]).square()
            + color / (0.035 + 0.11 * pick()[:, :, 0]).square()
        )
        num = (120 + pick()[:, :, 0] * 950).long()
        whole = (q <= q.sort(1)[0].gather(1, num)).float()
        center = (torch.rand_like(dist) * whole).argmax(1)
        dx = xy - xy[center, None]
        rad = dx.square().sum(2) + 1.0e5 * (1 - whole)
        local = (rad <= rad.kthvalue(48, dim=1).values[:, None]).float()
        u = (dx * torch.randn(N, 1, 2, device=x.device)).sum(2)
        texture = (u - (u * whole).sum(1, keepdim=True) / whole.sum(1, keepdim=True)) * whole
        d = (z - ((z * whole[:, :, None]).sum(1) / whole.sum(1, keepdim=True))[:, None]) * whole[
            :, :, None
        ]
        d = d - (d @ self.R.T) @ self.pinv
        v = torch.randn(N, self.b, 1, device=x.device)
        for _ in range(4):
            v = F.normalize(d.transpose(1, 2) @ (d @ v), dim=1, eps=1.0e-10)
        v = v - (self.pinv.T @ (self.R @ v))
        masks = torch.stack([local, whole, texture], 2)
        return (
            F.normalize(masks, dim=1)[:, :, :, None]
            * F.normalize(v.squeeze(-1), dim=1)[:, None, None, :]
        ).flatten(2)


def prior_loss(model, h, m, x, lam=0.085, leak=0.35, rel=0.40, angle=5.0):
    if lam:
        probe = model.perturb(x)
        y, d = model(h, m, probe)
        p = probe.unflatten(-1, (-1, model.b))
        s = (d * p).sum((1, 3))
        J = (d - p).square().sum((1, 3))
        E = (d.square().sum(-1) * (p.square().sum(-1) == 0)).sum(1)
        z = J + leak * E / (0.08 + s.square()) + 0.30 * (1.0 - s).square()
        risk = 0.5 * (z[:, 0] + z[:, 1]) + 0.22 * z[:, 2]
        aux = torch.cat([E, J, s], 1).mean(0).detach()
    else:
        y = model(h, m)
        risk = 0.0
        aux = None
    err = y - x
    scale = 1 - rel + 0.015 * rel / (0.001 + x.square().mean(1, keepdim=True))
    rm = 1.0e4 * (err.square() * scale).mean()
    a = (F.normalize(y, dim=1) - F.normalize(x, dim=1)).square().sum(1).add(0.000025).sqrt().mean()
    cost = rm + angle * a + lam * risk
    return cost.mean(), aux


def train_prior(train, val, steps, seed, probe_weight, device, moments):
    """Optimize one prior and select its EMA by relative SAM and RMSE."""
    if steps < 1 or train.role != "train" or val.role != "val":
        raise ValueError("Expected training and validation splits and positive steps.")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PriorTrainingModel(train.b, train.q, moments).to(device)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.003, foreach=False)
    parameters = list(net.parameters())
    averaged = list(ema.parameters())
    baseline = evaluate(val, bicubic, full=False)
    triggers = {(steps * i + 99) // 100 for i in (10, 25, 40, 55, 70, 80, 90, 100)}
    best = float("inf")
    best_state = None

    @torch.inference_mode()
    def predict(h, m):
        y = ema(as_image_tensor(h, device), as_image_tensor(m, device))
        return y.permute(0, 2, 3, 1).cpu().numpy()

    for step in range(1, steps + 1):
        rate = (
            0.0008 * min(step / 100, 1) * (0.035 + 0.965 * (1 + np.cos(np.pi * step / steps)) * 0.5)
        )
        opt.param_groups[0]["lr"] = float(rate)
        tile = train.tiles[rng.integers(len(train.tiles), size=1)[0]]
        aug = int(rng.integers(8))

        def transform(x):
            if aug & 1:
                x = x[:, ::-1]
            if aug & 2:
                x = x[:, :, ::-1]
            if aug & 4:
                x = x.transpose(0, 2, 1, 3)
            return as_image_tensor(x, device)

        h, m, x = map(transform, train.batch([tile]))
        opt.zero_grad(set_to_none=True)
        loss, _ = prior_loss(net, h, m, x, lam=probe_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, parameters, max(0.01, 1 / (step + 1)))
        if step in triggers:
            metrics = evaluate(val, predict, full=False)
            value = score(metrics, baseline)
            print(f"Step {step}/{steps}  validation score {value:.6f}", flush=True)
            if value < best:
                best = value
                best_state = ema.export_state()
    if best_state is None:
        raise FloatingPointError("No finite validation score.")
    return prior_from_state(best_state, train.q, device)


def train_scene(
    train,
    val,
    *,
    steps=12000,
    seed=17,
    device="cpu",
    spectral_windows=192,
    fit_windows=64,
    post_path=None,
    reference_path=None,
    variants=("full",),
    prior_paths=None,
    save_priors=None,
    save_reference=None,
    reuse=None,
):
    """Fit both priors once, then share statistics across the requested variants."""
    from threadpoolctl import threadpool_limits

    from .calibration import estimate_reference
    from .checkpoint import load_model
    from .fitting import fit_coefficients
    from .model import CSRTFuse
    from .reference import SpectralReference
    from .responses import collect_statistics
    from .spectral import fit_spectral_map

    if (train.name, train.q, train.b) != (val.name, val.q, val.b):
        raise ValueError("Train and validation data must describe the same scene and scale.")
    if train.role != "train" or val.role != "val":
        raise ValueError("Expected train and val splits.")
    if post_path and reference_path:
        raise ValueError("Choose one spectral input.")
    if not 1 <= fit_windows <= spectral_windows <= len(train.tiles):
        raise ValueError(f"Expected 1 <= fit windows <= spectral windows <= {len(train.tiles)}.")

    def keep_prior(model, label):
        if save_priors is None:
            return
        from pathlib import Path

        folder = Path(save_priors)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{train.name}_x{train.q}_s{seed}_{label}.pt"
        temp = path.with_suffix(".pt.tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                q=train.q,
                scene=train.name,
                seed=seed,
                bands=train.b,
                role=label,
            ),
            temp,
        )
        temp.replace(path)

    if reuse:
        if prior_paths or post_path:
            raise ValueError("A bundled checkpoint already contains priors and a spectral map.")
        bundled = load_model(reuse, scene=train.name, scale=train.q, seed=seed, device=device)
        main, auxiliary = bundled.main, bundled.auxiliary
    elif prior_paths is None:
        moments = regression(train)
        if torch.device(device).type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        print("Training main prior", flush=True)
        main = train_prior(train, val, steps, seed, 0.085, device, moments)
        keep_prior(main, "main")
        print("Training auxiliary prior", flush=True)
        auxiliary = train_prior(train, val, steps, seed, 0.0, device, moments)
        keep_prior(auxiliary, "auxiliary")
    else:

        def read_prior(path, role):
            obj = torch.load(path, map_location="cpu", weights_only=True)
            if (
                obj.get("q", train.q) != train.q
                or obj.get("bands", train.b) != train.b
                or obj.get("scene", train.name) != train.name
                or obj.get("role", role) != role
                or obj.get("seed", seed) != seed
            ):
                raise ValueError("Prior metadata does not match the requested run.")
            return prior_from_state(obj.get("model", obj), train.q, device)

        main, auxiliary = map(read_prior, prior_paths, ("main", "auxiliary"))
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(np.random.SeedSequence([seed, 718, train.q]))
    locations = [
        train.tiles[i] for i in rng.choice(len(train.tiles), spectral_windows, replace=False)
    ]
    with threadpool_limits(limits=1, user_api="blas"):
        if reuse and not reference_path:
            post = bundled.post
        elif post_path:
            with np.load(post_path, allow_pickle=False) as values:
                post = values["post"]
        else:
            if reference_path:
                ref = SpectralReference.load(main, reference_path)
            else:
                print("Estimating the spatial profiles and spectral reference", flush=True)
                ref = estimate_reference(main, train, locations, seed)
            if save_reference:
                from pathlib import Path

                path = Path(save_reference)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path,
                    theta=ref.theta.cpu().numpy(),
                    alpha=ref.alpha.cpu().numpy(),
                    post=ref.post,
                )
            print("Fitting the constrained spectral map", flush=True)
            post = fit_spectral_map(main, train, locations, seed, ref)
        basis = CSRTFuse(main, auxiliary, post, np.zeros(24))
        print("Collecting image and transfer statistics", flush=True)
        stats, events = collect_statistics(basis, train, locations[:fit_windows], seed)
        return {
            variant: CSRTFuse(main, auxiliary, post, fit_coefficients(stats, events, variant))
            for variant in variants
        }
