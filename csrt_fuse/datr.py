"""Destination-Aware Transfer Regularization on the anchor and eight transfer terms."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DATRTerms:
    quadratic: np.ndarray
    grams: np.ndarray
    targets: np.ndarray
    weights: np.ndarray

    def excess(self, x):
        """Squared positive parts and half of their gradient."""
        products = self.grams @ x
        excess = np.maximum(0.0, products @ x + self.targets)
        weighted = excess * self.weights
        return excess @ weighted, 2.0 * (weighted @ products)


def build_datr_terms(stats, events, variant="full", mean_weight=12.0, window_weight=280.0):
    """Combine two spectral groups, seven spatial modes and per-event penalties."""
    count = len(events["J"])
    n = len(stats["local_s"][0])
    regularizer = np.zeros((n, n))
    matrices, targets, weights = [], [], []

    def enabled(key):
        if variant == "no_slope_targets":
            return key != "s"
        if variant == "no_separate_l":
            return key != "L"
        return True

    def add(key, g, target, weight):
        if enabled(key):
            matrices.append((g + g.T) * 0.5)
            targets.append(target)
            weights.append(weight * mean_weight)

    rate = 1.13
    for group in (0, 1):
        slope = rate * (1.55 if group else 1.0)

        def value(mode, key):
            if key == "sum":
                return value(mode, "E") + value(mode, "L")
            return stats[mode + "_" + key][group] / float(stats.get(mode + "_wt", count))

        def difference(mode, key):
            raw = value(mode, key)
            if key == "s":
                # s(reference) - s(c) is linear because the first coefficient is one.
                g = np.zeros((n, n))
                g[0] -= 0.5 * raw
                g[:, 0] -= 0.5 * raw
            else:
                g = raw / raw[0, 0]
            g[0, 0] = 0.0
            return g

        main = ("local", "whole", "weak")
        for mode in (*main, "contact", "edge", "core", "apart"):
            term = 0.1 * value(mode, "J")
            if mode != "weak":
                avg = stats[mode + "_mean"][group] / count
                term += 18.0 * (stats[mode + "_mom"][group] / count - np.outer(avg, avg))
            term[0] = term[:, 0] = 0
            regularizer += term / 14
        for mode in main:
            target = (0.0055 if mode == "local" else 0.0045) * slope * (1.5 if group else 1.0)
            add("s", difference(mode, "s"), target, 28.0 / 3)
        for key, weight in [("J", 1.1), ("E", 0.55)]:
            add(key, np.mean([difference(m, key) for m in main], 0), 0.038 * rate, weight)
        for mode in ("edge", "core"):
            outside = difference(mode, "E")
            add("E", outside, 0.014 * rate, 1.8)
            add("J", difference(mode, "J"), 0.006 * rate, 2.5)
            add("s", difference(mode, "s"), 0.001 * slope, 5.0)
            if enabled("E"):
                regularizer += 0.0025 * outside
        for key, target, weight in [
            ("s", 0.006, 24.0),
            ("J", 0.03, 1.0),
            ("sum", 0.042, 2.4),
            ("E", 0.036, 0.7),
            ("L", 0.029, 3.6),
        ]:
            g = difference("contact", key)
            add(key, g, target * (slope if key == "s" else rate), weight)
            if key == "sum" and enabled(key):
                regularizer += 0.0025 * g
        for key, target, weight in [("s", 0.004, 6.3), ("J", 0.02, 0.28), ("sum", 0.03, 0.28)]:
            add(key, difference("apart", key), target * rate, weight)
        for mode in ("local", "whole", "contact", "core", "edge"):
            g = value(mode, "J")
            g = g / g[0, 0]
            g[0] = g[:, 0] = 0.0
            regularizer += 0.02 * g

    # Normalize each destination independently. A median floor limits tiny denominators.
    for key, weight in [
        ("sum", 2.0),
        ("L", 0.56),
        ("E", 1.0),
        ("inner", 2.0),
        ("J", 0.18),
        ("s", 5.0),
    ]:
        if not enabled(key):
            continue
        raw = events["E"] + events["L"] if key == "sum" else events[key]
        g = raw.reshape(-1, n, n).astype(float)
        g = 0.5 * (g + g.transpose(0, 2, 1))
        if key != "s":
            ref = g[:, 0, 0]
            denom = np.maximum(0.15 * np.median(ref), ref)
            if np.any(denom <= 0):
                raise ValueError(f"Degenerate {key} response energy.")
            g /= denom[:, None, None]
        g[:, 0, 0] = 0.0
        matrices.extend(g)
        weights.extend([window_weight * weight / len(g)] * len(g))
        targets.extend([0.002 if key in ("inner", "J") else 0.0] * len(g))
    return DATRTerms(
        0.5 * (regularizer + regularizer.T),
        np.stack(matrices),
        np.array(targets),
        np.array(weights),
    )
