"""Construct different-class test pairs from external land-cover labels."""

import numpy as np
from scipy.ndimage import distance_transform_edt, label

from .data import SCENES, split_box


def label_strip(path, scene, split):
    import h5py
    from scipy.io import loadmat

    key = {"PaviaU": "paviaU_gt", "Houston18": "map", "Chikusei": "gt"}[scene]
    if path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            array = f[key][:]
    else:
        array = loadmat(path, variable_names=[key])[key]
    shape = SCENES[scene][:2]
    if array.shape == shape[::-1]:
        array = array.T
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite label map for {scene} with shape {shape}.")
    y, x, Y, X = split_box(scene, split)
    return array[y:Y, x:X]


def _components(labels):
    for cls in np.unique(labels):
        if cls == 0:
            continue
        regions, count = label(labels == cls)
        for i in range(1, count + 1):
            support = regions == i
            if support.sum() >= 48:
                yield int(cls), support


def null_direction(spectra, response):
    """First feasible component of the HSI spectra after removing the MSI subspace."""
    x = np.asarray(spectra, dtype=float)
    allowed = x.min(0) > 0.0002
    if allowed.sum() < 6:
        return None
    r = response[:, allowed]
    if np.linalg.matrix_rank(r) < 4:
        return None
    centered = x[:, allowed] - x[:, allowed].mean(0)
    v = centered - (centered @ r.T) @ np.linalg.pinv(r.T)
    eigenvalues, vectors = np.linalg.eigh(v.T @ v / len(v))
    d = vectors[:, -1].copy()
    d -= np.linalg.pinv(r) @ (r @ d)
    d /= max(np.linalg.norm(d), 1.0e-12)
    direction = np.zeros(x.shape[1])
    direction[allowed] = d
    limit = 0.99 * np.min(x.min(0)[allowed] / np.maximum(np.abs(d), 1.0e-15))
    direction *= min(
        0.006 * np.sqrt(len(direction)), 0.5 * np.sqrt(max(0.0, eigenvalues[-1])), limit
    )
    return direction if np.linalg.norm(direction) >= 1.0e-7 else None


def select_pair(labels, cube, response):
    """Select the closest feasible pair in a fully valid, disjoint 72-pixel window."""
    parts = list(_components(labels))
    candidates = []
    grid = np.indices((72, 72))
    for i, (a, source) in enumerate(parts):
        distance, nearest = distance_transform_edt(~source, return_indices=True)
        for j, (b, target) in enumerate(parts[i + 1 :], i + 1):
            if a == b:
                continue
            ids = np.flatnonzero(target)
            center = ids[np.argmin(distance.ravel()[ids])]
            point = tuple(nearest.reshape(2, -1)[:, center])
            candidates.append(
                (
                    distance.flat[center],
                    -min(source.sum(), target.sum()),
                    i,
                    j,
                    point,
                    divmod(center, 72),
                )
            )

    def closest(support, point):
        dist = ((grid - np.array(point)[:, None, None]) ** 2).sum(0)
        ids = np.flatnonzero(support)
        out = np.zeros(5184, bool)
        out[ids[np.argsort(dist.ravel()[ids], kind="stable")[:48]]] = True
        return out.reshape(72, 72)

    for gap, _, i, j, p, q in sorted(candidates):
        S = closest(parts[i][1], p)
        T = closest(parts[j][1], q)
        d = null_direction(cube[S | T], response)
        if d is not None:
            return S, T, np.stack([d, d]), float(gap)
    return None


def paired_windows(ds, labels):
    for y in range(0, ds.h - 71, 72):
        for x in range(0, ds.w - 71, 72):
            area = np.s_[y : y + 72, x : x + 72]
            if not (ds.v[area].all() and labels[area].any()):
                continue
            h, m, cube = ds.tile(y, x)
            pair = select_pair(labels[area], cube, ds.r)
            if pair is not None:
                yield y, x, h, m, pair
