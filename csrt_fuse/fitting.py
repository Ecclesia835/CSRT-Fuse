"""Joint fit of transfer, NIRC and MSI-only coefficients."""

import numpy as np
from scipy.optimize import minimize

from .datr import build_datr_terms

# Zero-based indices in [anchor, alpha, beta, gamma].
EXCLUDED = {
    "full": (),
    "base": range(9, 17),
    "datr_only": range(9, 17),
    "nirc_only": (),
    "j_only": (),
    "no_slope_targets": (),
    "no_separate_l": (),
    "no_local_inverses": range(5, 9),
    "one_network": (17, 18, 19),
    "no_group_average": (20, 21, 24),
}


def _fit_j_only(matrix, noise, stats, noise_limit):
    """Use normalized J across seven patterns and two spectral directions."""
    for mode in ("local", "whole", "weak", "edge", "core", "contact", "apart"):
        for g in stats[mode + "_J"]:
            matrix[:9, :9] += 0.30 * (g / g[0, 0]) / 14
    matrix += 0.00016 * np.eye(25)
    matrix[1:9, 1:9] += 0.001 * np.eye(8)
    scale = np.sqrt(np.maximum(matrix.diagonal()[1:], 0.001))
    basis = np.eye(25)[:, 1:] / scale
    anchor = np.eye(25)[0]

    def expand(v):
        return anchor + basis @ v[:-1]

    def objective(v):
        c = expand(v)
        return c @ matrix @ c + 2 * v[-1], np.r_[2 * basis.T @ matrix @ c, 2.0]

    def constraint(v):
        c = expand(v)
        return noise_limit - c @ noise @ c

    def gradient(v):
        return np.r_[-2 * (expand(v) @ noise) @ basis, 0.0]

    bounds = np.r_[np.full(8, 0.8), np.full(16, 1.5)] * scale
    result = minimize(
        objective,
        np.r_[np.zeros(24), 0.1],
        jac=True,
        method="SLSQP",
        constraints=[dict(type="ineq", fun=constraint, jac=gradient)],
        bounds=list(zip(-bounds, bounds)) + [(0.0, 2.0)],
        options=dict(ftol=1.0e-11, maxiter=350),
    )
    if not result.success or constraint(result.x) <= -1.0e-7:
        raise RuntimeError(f"J-only fit failed: {result.message}")
    return expand(result.x)[1:]


def fit_coefficients(
    stats, events, variant="full", *, mean_weight=12.0, window_weight=280.0, noise_limit=1.026
):
    """Minimize the joint objective with analytic gradients and a quadratic noise budget."""
    if variant not in EXCLUDED:
        raise ValueError(f"Unknown variant {variant}.")
    active = np.array([i for i in range(1, 25) if i not in EXCLUDED[variant]])
    noise = np.zeros((25, 25))
    noise[:17, :17] = stats["noise"] / stats["noise"][0, 0]
    noise = (noise + noise.T) * 0.5
    matrix = sum(
        w * stats[k] / stats[k][0, 0]
        for k, w in (("mse", 0.4), ("ang", 0.25), ("rel", 0.15), ("tex", 0.2))
    )
    if variant == "j_only":
        return _fit_j_only(matrix, noise, stats, noise_limit)
    matrix += 0.00016 * np.eye(25)
    matrix[1:9, 1:9] += 0.001 * np.eye(8)
    matrix = 0.5 * (matrix + matrix.T)
    reg = None
    if variant not in ("base", "nirc_only"):
        reg = build_datr_terms(stats, events, variant, mean_weight, window_weight)
        matrix[:9, :9] += reg.quadratic
    if not (np.isfinite(noise).all() and np.isfinite(matrix).all()):
        raise ValueError("The training statistics must be finite.")
    scale = np.maximum(0.025, np.sqrt(matrix.diagonal()[active].clip(0)))

    def expand(v):
        x = np.zeros(25)
        x[0] = 1.0
        x[active] = v / scale
        return x

    def value(v):
        x = expand(v)
        grad = matrix @ x
        cost = x @ grad
        if reg is not None:
            penalty, derivative = reg.excess(x[:9])
            cost += penalty
            grad[:9] += derivative
        return cost, 2 * grad[active] / scale

    def slack(v):
        x = expand(v)
        return noise_limit - x @ noise @ x

    def jac(v):
        return -2 * (noise @ expand(v))[active] / scale

    bounds = np.where(active <= 8, 0.8, 1.5) * scale
    result = minimize(
        value,
        np.zeros(len(active)),
        jac=True,
        method="SLSQP",
        constraints=[dict(type="ineq", fun=slack, jac=jac)],
        bounds=list(zip(-bounds, bounds)),
        options=dict(ftol=2e-12, maxiter=400),
    )
    if not result.success or slack(result.x) <= -1.0e-7:
        raise RuntimeError(
            f"Coefficient fit failed ({variant}): {result.message}, slack={slack(result.x):g}"
        )
    return expand(result.x)[1:]
