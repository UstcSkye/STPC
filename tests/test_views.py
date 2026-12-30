"""Small CPU tests. No downloads, benchmark inputs or accelerators required."""

from zipfile import ZipFile

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from stpc.config import DATASETS, ROUNDS, counts
from stpc.data import read_source, unpack, windows
from stpc.direct import direct
from stpc.refined import DLinear, choose, decompose, refine, student
from stpc.routing import describe, route
from stpc.storage import ASSETS, frozen, read


def series():
    return np.random.default_rng(34).normal(8, 2, size=(106, 60, 3)).astype("f")


def test_data_roundtrip(tmp_path):
    a = series()
    x, _ = windows(a)
    y = a[np.arange(len(x))[:, None] + np.arange(12, 24)]
    path = tmp_path / "train.npz"
    np.savez(path, x=x, y=y)
    np.testing.assert_array_equal(unpack(path, x.shape), a)
    with ZipFile(tmp_path / "demo.zip", "w") as f:
        f.write(path, "windows/train.npz")
    np.testing.assert_array_equal(read_source(tmp_path, "demo", "train", x.shape), a)
    y[1, 0, 0, 0] += 2
    np.savez(path, x=x, y=y)
    with pytest.raises(ValueError, match="Nonconsecutive"):
        unpack(path, x.shape)


def test_defaults_and_assets():
    for (c, d), expected in zip(
        DATASETS.items(), [(119, 118), (119, 192), (119, 430), (128, 328), (153, 354)]
    ):
        assert counts(d.windows[0], d.sites) == expected
        for seed in d.seeds:
            a = frozen(c, seed)
            assert len(a) == len(set(a)) == expected[1]
            assert 0 <= min(a) <= max(a) < d.sites
        if c in ("GBA", "GLA"):
            assert sorted(read(ASSETS / f"{c}_order.json")) == list(range(d.sites))


def test_routing():
    a = series()
    a[7:10, 2:4, 0] = 0
    f = describe(a, block=8)
    np.testing.assert_array_equal(f, describe(a))
    f[1] = f[0]
    anchors = np.arange(12)
    dense = route(f, anchors, blocked=False)
    blocked = route(f, anchors, bn=13, bk=3)
    for k in ["w", "A", "indices"]:
        np.testing.assert_array_equal(blocked[k], dense[k])
    np.testing.assert_array_equal(blocked["P"].toarray(), dense["P"].toarray())
    np.testing.assert_array_equal(blocked["indices"][anchors, 0], anchors)
    np.testing.assert_allclose(blocked["P"].sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(blocked["w"].sum(), len(f), rtol=1e-5)


def test_pooled_targets_and_ablation():
    a = series()
    anchors = np.arange(12)
    v, r, m = direct(a, 3, 0.25, 0.2, anchors=anchors)
    mat = csr_matrix((r["pool"], r["indices"], r["indptr"]), shape=(12, 60))
    mu, sd = m["normalization"][0]
    y = (mat @ a[:, :, 0].T).T[r["windows"][:, None] + np.arange(12, 24)]
    np.testing.assert_allclose((y.astype("d") - mu) / sd, v["y"], atol=2e-6)
    for variant in ["response_hard", "segment_random"]:
        _, z, _ = direct(a, 3, 0.25, 0.2, anchors=anchors, variant=variant)
        if variant == "response_hard":
            np.testing.assert_array_equal(r["windows"], z["windows"])
            assert len(z["indices"]) == a.shape[1]
            np.testing.assert_allclose(z["pool"], np.repeat(1 / z["mass"], z["mass"].astype(int)))
        else:
            np.testing.assert_array_equal(r["pool"], z["pool"])
            assert all(
                i in g for i, g in zip(z["windows"], np.array_split(np.arange(m["M"]), m["B"]))
            )


def test_refinement(tmp_path):
    torch.set_num_threads(1)
    x = torch.randn(4, 12, 12)
    model = DLinear()
    torch.testing.assert_close(model(x), student(decompose(x), model.snapshot()))
    a = series()
    train, val = a[:70], a[70:]
    v, _, info = direct(train, 2, 0.25, 0.2, anchors=np.arange(12))
    original = {k: t.clone() for k, t in v.items()}
    rng = torch.random.get_rng_state()
    tuned, log, _ = refine(v, train, val, info["normalization"], 2, torch.device("cpu"), tmp_path)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert tuple(log["scores"]) == ROUNDS == (0, 5, 10, 15, 20)
    assert all(len(score["curve"]) == 20 for score in log["scores"].values())
    assert log["selected"] == choose(log["scores"])
    assert choose({r: {"rrmse": 0.1} for r in ROUNDS}) == 0
    assert len(log["trajectory"]) == 20
    for k, t in original.items():
        assert torch.equal(t, v[k])
    for k in ["x", "w"]:
        assert torch.equal(v[k], tuned[k])
    assert torch.isfinite(tuned["y"]).all()
    model.load_state_dict(torch.load(tmp_path / "best_probe.pt", weights_only=True))
    cached, second, _ = refine(
        v,
        train,
        val,
        info["normalization"],
        2,
        torch.device("cpu"),
        tmp_path,
        tmp_path / "experts.pt",
    )
    assert log["scores"] == second["scores"]
    assert torch.equal(tuned["y"], cached["y"])
