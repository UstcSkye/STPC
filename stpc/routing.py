"""Fixed STPC response features and two-axis exact routing. No approximate neighbors."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.cluster import KMeans, MiniBatchKMeans


def chunks(n, size):
    for lo in range(0, n, size):
        yield slice(lo, min(n, lo + size))


def standard(x):
    return (x - x.mean(0)) / x.std(0).clip(1e-5) / np.sqrt(x.shape[1])


def describe(s, side=3, smooth=10, block=512):
    """Condition 12 history offsets and 3 future changes on nine level/trend states."""
    M, N = len(s) - 23, s.shape[1]

    def base(sl):
        z = np.asarray(s[sl.start : sl.stop + 11, :, 0], dtype=np.float32)
        prev = z[: sl.stop - sl.start]
        level = z[11:]
        trend = (z[9:-2] + z[10:-1] + level) / 3 - (prev + z[1:-10] + z[2:-9]) / 3
        ok = (
            (prev != 0)
            & (z[1:-10] != 0)
            & (z[2:-9] != 0)
            & (z[9:-2] != 0)
            & (z[10:-1] != 0)
            & (level != 0)
        )
        return level, trend, ok

    # Offset counts every eligible origin in time-major then site-major order.
    samples = [[], []]
    offset = 0
    for sl in chunks(M, block):
        level, trend, good = base(sl)
        for sample, v in zip(samples, (level, trend)):
            sample.append(v[good][(-offset) % 16 :: 16].copy())
        offset += int(good.sum())
    if not offset:
        raise ValueError("No valid windows")
    bounds = [np.quantile(np.concatenate(x), np.arange(1, side) / side) for x in samples]
    del samples
    C = side**2
    total = np.zeros((16, C, N), dtype="d")
    hits = np.zeros_like(total, dtype="int64")
    for sl in chunks(M, block):
        level, trend, good = base(sl)
        rows, sites = np.nonzero(good)
        indices = (
            side * np.searchsorted(bounds[0], level[good]) + np.searchsorted(bounds[1], trend[good])
        ) * N + sites

        def add(k, mask, v, indices=indices):
            i = indices[mask]
            hits[k] += np.bincount(i, minlength=C * N).reshape(C, N)
            total[k] += np.bincount(i, weights=v[mask], minlength=C * N).reshape(C, N)

        l = level[good]
        add(0, slice(None), l)
        for k, lag in enumerate([*range(12), 12, 17, 23], 1):
            val = np.asarray(s[sl.start + rows + lag, sites, 0], dtype="f")
            add(k, val != 0, val - l)
    prior = total.sum(2, keepdims=True) / hits.sum(2, keepdims=True).clip(1)
    v = (total + smooth * prior) / (hits + smooth)
    occ = hits[0] / hits[0].sum(0).clip(1)
    h = np.concatenate((occ[None], v[:13]), axis=0).transpose(2, 1, 0).reshape(N, -1)
    r = v[13:].transpose(2, 1, 0).reshape(N, -1)
    return np.ascontiguousarray(
        np.concatenate([standard(np.ascontiguousarray(a)) for a in (h, r)], axis=1), dtype="f"
    )


def route(features, anchors, knn=4, bn=1024, bk=128, blocked=True):
    """Compute site assignment masses and separately normalized prototype pools."""
    n, k = len(features), len(anchors)
    if not 1 <= knn <= k:
        raise ValueError("Neighbor count must be between 1 and K")
    size = min(max(2, knn), k)
    top = np.empty((n, size), dtype="i")
    distances = np.empty_like(top, dtype="d")
    if blocked:
        bn, bk = min(bn, n), min(bk, k)
    else:
        bn, bk = n, k
    for sites in chunks(n, bn):
        sel = np.empty((sites.stop - sites.start, 0), dtype="i")
        rank = np.empty_like(sel, dtype="d")
        for sub in chunks(k, bk):
            a = anchors[sub]
            d = cdist(features[sites], features[a], metric="sqeuclidean")
            valid = np.flatnonzero((a >= sites.start) & (a < sites.stop))
            d[a[valid] - sites.start, valid] = -np.finfo(float).eps
            # Ordered anchor blocks and stable sorts make every tie favor its smaller global index.
            i = np.argsort(d, axis=1, kind="stable")[:, :size].copy()
            v = np.take_along_axis(d, i, axis=1)
            del d
            indices = np.concatenate([sel, i + sub.start], axis=1)
            tmp = np.concatenate([rank, v], axis=1)
            q = np.argsort(tmp, axis=1, kind="stable")[:, :size]
            sel = np.take_along_axis(indices, q, axis=1)
            rank = np.take_along_axis(tmp, q, axis=1)
        top[sites] = sel
        distances[sites] = rank
    gaps = distances[:, 1] - distances[:, 0]
    positive = gaps[gaps > 1e-12]
    tau = float(np.median(positive)) if len(positive) else 1.0
    near = top[:, :knn]
    slots = near.ravel()
    scores = -distances[:, :knn].ravel() / tau
    A = softmax(scores.reshape(near.shape), axis=1)
    mass = np.bincount(slots, weights=A.ravel(), minlength=k)
    peaks = np.full(k, -np.inf)
    np.maximum.at(peaks, slots, scores)
    pool = np.exp(scores - peaks[slots])
    pool /= np.bincount(slots, weights=pool, minlength=k)[slots]
    P = csr_matrix(
        (pool.astype("f"), (slots, np.repeat(np.arange(n), near.shape[1]))), shape=(k, n)
    )
    np.testing.assert_allclose(P.sum(1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(A.sum(1), 1.0)
    np.testing.assert_allclose(mass.sum(), n)
    np.testing.assert_array_equal(near[anchors, 0], np.arange(k))
    return {
        "P": P,
        "w": mass.astype("f"),
        "tau": tau,
        "indices": near,
        "A": A,
        "gaps": gaps,
        "bn": bn,
        "bk": bk,
    }


def anchors_from(features, seed, k=None):
    if k is None:
        k = round(len(features) * 0.05)
    km = MiniBatchKMeans(
        n_clusters=k, batch_size=512, n_init=3, max_iter=50, random_state=seed
    ).fit(features)
    labels = km.predict(features)
    distances = ((features - km.cluster_centers_[labels]) ** 2).sum(1)
    selected = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        selected.append(members[np.argmin(distances[members])])
    remaining = np.setdiff1d(np.arange(len(features)), selected)
    selected.extend(remaining[np.argsort(-distances[remaining])[: k - len(selected)]])
    return np.sort(selected)


def history_clusters(raw, seed, count):
    n, h, sites = raw.shape
    history = np.concatenate((raw[:, 0], raw[-1, 1:])).astype(np.float32)
    multiplicity = np.convolve(np.ones(n), np.ones(h)).astype(np.float32)
    features = np.ascontiguousarray((history * np.sqrt(multiplicity[:, None])).T)
    km = KMeans(n_clusters=count, n_init=3, max_iter=50, algorithm="lloyd", random_state=seed).fit(
        features
    )
    labels = km.labels_
    mass = np.bincount(labels, minlength=count)
    assert np.all(mass > 0)
    # Representatives label the clusters. The input trajectory is the member mean.
    dist = np.square(features - km.cluster_centers_[labels]).sum(axis=1)
    anchors = np.array(
        [
            group[dist[group].argmin()]
            for group in (np.flatnonzero(labels == j) for j in range(count))
        ]
    )
    order = np.argsort(anchors)
    cluster = np.argsort(order)[labels]
    weights = (1.0 / mass[labels]).astype(np.float32)
    matrix = csr_matrix((weights, (cluster, np.arange(sites))), shape=(count, sites))
    np.testing.assert_array_equal(matrix.getnnz(axis=0), np.ones(sites))
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.0, atol=1e-5)
    return anchors[order], matrix, mass[order].astype(np.float32), None
