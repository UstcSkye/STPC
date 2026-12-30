"""Read the official, already split windows. No resplitting or cross-split stitching."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .config import DATASETS, SPLITS


def windows(series):
    xy = np.lib.stride_tricks.sliding_window_view(series, 24, axis=0).transpose(0, 3, 1, 2)
    return xy[:, :12], xy[:, 12:, :, 0]


def unpack(path, shape):
    """Reconstruct one timeline, checking every overlap before discarding duplicates."""
    with np.load(path, allow_pickle=False) as f:
        x, y = f["x"], f["y"]
    if x.shape != shape or y.shape != shape:
        raise ValueError(f"{path.name}: expected x and y {shape}, got {x.shape} and {y.shape}")
    if not (np.issubdtype(x.dtype, np.floating) and x.dtype == y.dtype):
        raise ValueError("Expected floating-point arrays of matching dtype")
    a = np.concatenate((x[:, 0], x[-1, 1:], y[-1]))
    if not np.isfinite(a).all():
        raise ValueError("Non-finite observations found")
    for offset in range(12):
        for part, start in ((x, offset), (y, offset + 12)):
            if not np.array_equal(a[start : start + len(x)], part[:, offset]):
                raise ValueError(f"Nonconsecutive windows in {path.name}, offset {start}")
    return a


def read_source(raw, name, split, shape):
    """Accept either an extracted split or a dataset ZIP with one copy of each NPZ."""
    source = Path(raw) / name
    path = source / (split + ".npz")
    if path.is_file():
        return unpack(path, shape)
    archive = source.with_suffix(".zip")
    if not archive.exists():
        raise FileNotFoundError(f"Expected {path} or {archive}")
    with ZipFile(archive) as package:
        matches = [m for m in package.infolist() if Path(m.filename).name == path.name]
        if len(matches) != 1:
            raise ValueError(f"{archive.name} needs one copy of {path.name}")
        with package.open(matches[0]) as member:
            return unpack(member, shape)


def prepare(name, raw, dest):
    spec = DATASETS[name]
    out = Path(dest) / name
    out.mkdir(parents=True, exist_ok=True)
    for split, m in zip(SPLITS, spec.windows):
        path = out / (split + ".npy")
        series = read_source(raw, name, split, (m, 12, spec.sites, spec.features))
        if path.exists():
            if not np.array_equal(np.load(path, mmap_mode="r"), series):
                raise FileExistsError(f"Different existing {path}. Choose another destination.")
        else:
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, series, allow_pickle=False)
            tmp.replace(path)
        print(name, split, series.shape, series.dtype, flush=True)
        del series
    (out / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": name,
                "target": spec.target,
                "target_channel": 0,
                "features": spec.features,
                "sites": spec.sites,
                "windows": spec.windows,
            },
            indent=2,
        )
    )


def load(root, name, split, features):
    spec = DATASETS[name]
    if features not in (1, spec.features):
        raise ValueError(f"Unsupported channel count for {name}")
    a = np.load(Path(root) / name / (split + ".npy"), mmap_mode="r", allow_pickle=False)
    shape = (spec.windows[SPLITS.index(split)] + 23, spec.sites, spec.features)
    if a.shape != shape:
        raise ValueError(f"{name} {split}: expected {shape}, got {a.shape}")
    return a[..., :features]


def stats(a):
    """Weight each timestamp by its exact multiplicity among input windows."""
    t, n, f = a.shape
    m = t - 23
    if m < 1:
        raise ValueError("A split needs at least 24 timestamps")
    ix = np.arange(t)
    mult = np.maximum(0, np.minimum(m - 1, ix) - np.maximum(ix - 11, 0) + 1)
    out = []
    for i in range(f):
        # Match the reference reduction on the five benchmarks. The synthetic
        # long-series sweep uses analytical counts and bounded temporaries.
        if m * n <= 16_000_000:
            col = np.ascontiguousarray(windows(a)[0][..., i])
            mu, sd = col.mean(dtype="d"), col.std(dtype="d")
            del col
        else:
            size = min(512, max(16, 2**20 // n))

            def total(transform, i=i, size=size):
                return sum(
                    (mult[j : j + size] * transform(a[j : j + size, :, i]).sum(1, dtype="d")).sum()
                    for j in range(0, t, size)
                ) / (12 * m * n)

            mu = total(lambda z: z)
            sd = np.sqrt(total(lambda z, mu=mu: np.square(z.astype("d") - mu)))
        if not np.isfinite(mu + sd) or sd <= 0:
            raise ValueError("Constant or invalid training channel")
        out.append((float(mu), float(sd)))
    return out


def normalize(x, norm):
    out = np.empty_like(x)
    for i, (mu, sd) in enumerate(norm):
        out[..., i] = (x[..., i] - mu) / sd
    return out


def context(train, norm):
    """Mean normalized history for each original location, computed on train only."""
    x = windows(train)[0]
    parts = []
    for i, (mu, sd) in enumerate(norm):
        col = np.ascontiguousarray(x[..., i])
        parts.append(((col - mu) / sd).mean(axis=0))
        del col
    return np.stack(parts, axis=-1).transpose(1, 0, 2).reshape(train.shape[1], -1)
