"""Registered scene splits and observation simulation."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from .geometry import H_SD, M_SD, axis, spectral

# H, W, bands, key, split axis (0 rows / 1 columns), lengths T,V,S, input divisor
SCENES = {
    "PaviaU": (610, 340, 103, "paviaU", 0, (312, 96, 144), 10000.0),
    "Houston18": (210, 954, 48, "ori_data", 1, (540, 144, 216), 1.0),
    "Chikusei": (2517, 2335, 128, "chikusei", 0, (1476, 384, 600), 10000.0),
}
RATIOS = (4, 3)
STEP, GAP = 12, 24
ROLES = ("train", "val", "test")


def stream_seed(*keys):
    """Deterministic observation and training streams for the experimental protocol."""
    # The namespace is part of the seed definition for the published observation protocol.
    namespace = "P6V13"
    return int.from_bytes(hashlib.sha256(repr((namespace,) + keys).encode()).digest()[:8], "little")


def split_box(name, role):
    h, w, _, _, dim, lengths, _ = SCENES[name]
    size = [h // STEP * STEP, w // STEP * STEP]
    top = [(h - size[0]) // 2, (w - size[1]) // 2]
    j = ROLES.index(role)
    top[dim] += sum(lengths[:j]) + j * GAP
    size[dim] = lengths[j]
    return top[0], top[1], top[0] + size[0], top[1] + size[1]


def starts(length, stride=72):
    if length < 72:
        raise ValueError("A window needs at least 72 pixels on each axis.")
    return sorted(set(range(0, length - 71, stride)) | {length - 72})


def read_scene(path, name, role):
    """Load only the requested strip from HDF5, MATLAB or a memory-mapped NPY."""
    import h5py
    from scipy.io import loadmat

    path = Path(path)
    height, width, bands, key = SCENES[name][:4]
    y, x, Y, X = split_box(name, role)

    def extract(array):
        if array.shape == (height, width, bands):
            return np.array(array[y:Y, x:X, :], copy=True, order="C")
        if array.shape == (bands, width, height):
            return np.ascontiguousarray(array[:, x:X, y:Y].T)
        raise ValueError(f"{name} expects HWC {(height, width, bands)} or its reversed axes.")

    if path.suffix == ".npy":
        return extract(np.load(path, mmap_mode="r", allow_pickle=False))
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            return extract(f[key])
    return extract(loadmat(path, variable_names=[key])[key])


def fill_missing(x, valid):
    if valid.all():
        return
    if not valid.any():
        raise ValueError("No valid observations in the requested split.")
    i, j = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    x[~valid] = x[i[~valid], j[~valid]]


class Scene:
    """A single split. Pixel validity and spatial normalization stay local to it."""

    @classmethod
    def from_file(cls, path, name, role, scale):
        return cls(read_scene(path, name, role), name, role, scale, SCENES[name][-1])

    def __init__(self, cube, name, role, scale, divisor=1.0):
        self.q = q = scale
        self.role = role
        self.name = name
        self.div = np.float32(divisor)
        self.h, self.w, self.b = h, w, b = cube.shape
        if role not in ROLES or q not in RATIOS or min(h, w) < 72 or h % q or w % q or b < 6:
            raise ValueError(
                "Expected a valid split and an HWC cube with dimensions divisible by scale."
            )
        self.r = spectral(b)
        # Match the input precision of the scene archives.
        dtype = None
        if self.name in SCENES:
            if self.div == 1:
                dtype = np.float32
            elif (
                np.issubdtype(cube.dtype, np.integer)
                and cube.dtype.itemsize > 2
                and cube.min() >= 0
                and cube.max() <= 65535
            ):
                dtype = np.uint16
        self.x = np.ascontiguousarray(cube, dtype=dtype)
        if not self.x.flags.writeable:
            self.x = self.x.copy()
        self.v = np.empty((h, w), bool)
        for i in range(0, h, 12):
            x = self.x[i : i + 12]
            self.v[i : i + 12] = np.isfinite(x).all(2) & (x.min(2) >= 0) & (x.max(2) > 0)
        if not self.v.all():
            self.x = self.x.copy()
            self.x[~self.v] = 0
        self._simulate()
        step = 12 if role == "train" else 72
        self.tiles = [
            (i, j)
            for i in starts(h, step)
            for j in starts(w, step)
            if role != "train" or self.v[i : i + 72, j : j + 72].all()
        ]
        if not self.tiles:
            raise ValueError("No complete valid training windows.")

    def _simulate(self):
        h, w, b, q = self.h, self.w, self.b, self.q
        rh, rm = [
            np.random.default_rng(stream_seed(self.name, self.role, q, t)) for t in ("H", "M")
        ]
        self.msi = np.empty((h, w, 4), np.float32)
        self.hsi = np.empty((h // q, w // q, b), np.float32)
        a, c = axis(h, q), axis(w, q)
        for i in range(0, h, 12):
            block = self.x[i : i + 12].astype(float) / self.div
            self.msi[i : i + 12] = block @ self.r.T + M_SD * rm.standard_normal((len(block), w, 4))
        fill_missing(self.msi, self.v)
        self.denominator = np.asarray(c @ (a @ self.v).T).T
        for i in range(0, h // q, 4):
            op = a[i : i + 4]
            lo, hi = op.indices.min(), op.indices.max() + 1
            mid = (op[:, lo:hi] @ self.x[lo:hi].reshape(hi - lo, -1)).reshape(
                op.shape[0], w, b
            ) / self.div
            block = np.stack([c @ line for line in mid])
            self.hsi[i : i + len(block)] = block / np.maximum(
                self.denominator[i : i + len(block), :, None], 1e-14
            ) + H_SD * rh.standard_normal(block.shape)
        fill_missing(self.hsi, self.denominator > 0.0)

    def tile(self, y, x):
        q = self.q
        return (
            self.hsi[y // q : (y + 72) // q, x // q : (x + 72) // q],
            self.msi[y : y + 72, x : x + 72],
            self.x[y : y + 72, x : x + 72].astype("f") / self.div,
        )

    def batch(self, origins):
        return tuple(np.stack(group) for group in zip(*(self.tile(*xy) for xy in origins)))

    def footprint(self, y, x):
        """Restrict the split-wide observation footprint to one fully valid window."""
        from scipy.sparse import diags, kron

        q = self.q
        start_y, start_x = y // q, x // q
        rows = slice(start_y, start_y + 72 // q)
        cols = slice(start_x, start_x + 72 // q)
        a = axis(self.h, q)[rows, y : y + 72]
        b = axis(self.w, q)[cols, x : x + 72]
        den = self.denominator[rows, cols]
        if den.min() <= 0 or not self.v[y : y + 72, x : x + 72].all():
            raise ValueError("The intervention footprint requires a fully valid window.")
        return (diags(1.0 / den.ravel()) @ kron(a, b, format="csr")).tocsr()
