"""Model-independent construction. Only the training timeline is accepted here."""

import time
from contextlib import contextmanager

import numpy as np
import torch
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .config import VARIANTS, counts
from .data import stats, windows
from .routing import anchors_from, chunks, describe, history_clusters, route


@contextmanager
def timed(record, name):
    start = time.perf_counter()
    yield
    record[name] = time.perf_counter() - start


def pool(series, matrix, ids, norm, block=128):
    """Pool each feature on the same support, then gather the shared 24-step slices."""
    b, k = len(ids), matrix.shape[0]
    x = np.empty((b, 12, k, series.shape[-1]), dtype="f")
    y = np.empty((b, 12, k), dtype="f")
    for sl in chunks(b, block):
        origins = ids[sl]
        left, right = int(origins[0]), int(origins[-1]) + 24
        ix = origins[:, None] - left + np.arange(24)
        for i, (mu, sd) in enumerate(norm):
            timeline = (matrix @ series[left:right, :, i].astype("f", copy=False).T).T
            values = (timeline[ix].astype("d") - mu) / sd
            x[sl, :, :, i] = values[:, :12]
            if i == 0:
                y[sl] = values[:, 12:]
    return x, y


def direct(
    train,
    seed,
    time_rate=0.1,
    space_rate=0.05,
    variant="full",
    neighbors=4,
    blocked=True,
    anchors=None,
):
    """Return a portable training view and its construction diagnostics.

    The optional anchor indices replay a frozen full routing for paired ablations.
    """
    if variant not in VARIANTS:
        raise ValueError(variant)
    if train.ndim != 3 or train.shape[0] < 24:
        raise ValueError("Expected [T,N,F], T >= 24")
    m, n = len(train) - 23, train.shape[1]
    b, k = counts(m, n, time_rate, space_rate)
    if anchors is not None and variant in ("history_soft", "kmeans_mean"):
        raise ValueError("This ablation must fit its own anchors")
    stages = {}
    block = min(512, max(16, 2**20 // n))
    with threadpool_limits(limits=4):
        with timed(stages, "statistics"):
            norm = stats(train)
        if variant == "kmeans_mean":
            with timed(stages, "lloyd"):
                anchors, P, mass, tau = history_clusters(windows(train)[0][..., 0], seed, k)
        else:
            with timed(stages, "descriptors"):
                features = describe(train, block=block)
                if variant == "history_soft":
                    features = np.ascontiguousarray(features[:, :126])
            with timed(stages, "anchors"):
                if anchors is None:
                    anchors = anchors_from(features, seed, k)
                anchors = np.asarray(anchors, dtype=np.int64)
                if (
                    len(anchors) != k
                    or len(np.unique(anchors)) != k
                    or anchors.min() < 0
                    or anchors.max() >= n
                ):
                    raise ValueError("Expected K distinct in-range anchors")
            with timed(stages, "routing"):
                hard = variant == "response_hard"
                r = route(features, anchors, knn=1 if hard else neighbors, blocked=blocked)
                P, mass, tau = r["P"], r["w"], r["tau"]
                if hard:
                    # Changing only k_nn to one retains distance weights. The
                    # hard ablation instead takes the uniform member mean.
                    ids = r["indices"][:, 0]
                    mass = np.bincount(ids, minlength=k).astype("f")
                    P = csr_matrix((1.0 / mass[ids], (ids, np.arange(n))), shape=(k, n))
        with timed(stages, "windows"):
            origins = np.rint(np.linspace(0, m - 1, b)).astype(np.int64)
            if variant == "segment_random":
                rng = np.random.default_rng(seed)
                origins = np.array([rng.choice(group) for group in np.array_split(np.arange(m), b)])
            x, y = pool(train, P, origins, norm, min(128, block))
    view = {
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(y),
        "w": torch.from_numpy(mass)[None, None],
    }
    spatial = {
        "anchors": anchors,
        "windows": origins,
        "indptr": P.indptr,
        "indices": P.indices,
        "pool": P.data,
        "mass": mass,
        "tau": float(tau) if tau is not None else np.nan,
    }
    info = {
        "build": seed,
        "variant": variant,
        "B": b,
        "K": k,
        "M": m,
        "N": n,
        "F": train.shape[-1],
        "normalization": norm,
        "time_rate": time_rate,
        "space_rate": space_rate,
        "neighbors": 1 if variant in ("response_hard", "kmeans_mean") else neighbors,
        "pairs": b * k,
        "retention": b * k / (m * n),
        "stages": stages,
        "nonzero_edges": int(np.count_nonzero(P.data)),
        "timestamp_coverage": len(np.unique(origins[:, None] + np.arange(24))) / len(train),
        "target_coverage": len(np.unique(origins[:, None] + np.arange(12, 24))) / (m + 11),
    }
    return view, spatial, info
