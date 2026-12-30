import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from stpc.config import DATASETS, Dataset
from stpc.experiments import Plan, parser
from stpc.forecast import fit
from stpc.scale import cases
from stpc.storage import build, read, write
from stpc.summarize import summarize


@pytest.mark.parametrize(
    "task,builds,fits",
    [
        ("rq1", 30, 90),
        ("rq1-matched", 18, 54),
        ("rq2", 30, 270),
        ("rq3", 90, 270),
        ("rq3-direct", 75, 225),
        ("rq4", 30, 0),
        ("rq4-single", 30, 0),
        ("rq5", 4, 26),
        ("rq5-epoch", 10, 15),
        ("rq5-hpo", 2, 36),
        ("rq7-budget", 60, 180),
        ("rq7-allocation", 60, 180),
        ("knn", 12, 36),
    ],
)
def test_plans(task, builds, fits):
    plan = Plan(parser().parse_args([task, "--dry-run"]))
    commands = []
    plan.execute = lambda kind, out, args: commands.append((kind, out, args))
    plan.run()
    assert Counter(k for k, _, _ in commands) == Counter(build=builds, fit=fits)
    assert len({p for _, p, _ in commands}) == len(commands)
    if task == "rq2":
        views = {p: args for k, p, args in commands if k == "build"}
        assert all(v["features"] == DATASETS[v["dataset"]].features for v in views.values())
        assert all(args["view"] in views for k, _, args in commands if k == "fit")
        assert all("rounds" not in args for _, _, args in commands)
    if task.startswith("rq4"):
        assert all(not args["replay"] and not args["bank"] for k, p, args in commands)


def test_scaling_cases():
    grid = list(cases("all"))
    assert len(grid) == len(set(grid)) == 60


def test_multichannel_selection_without_test_split(tmp_path, monkeypatch):
    import torch

    torch.set_num_threads(1)
    monkeypatch.setitem(DATASETS, "ERA5", Dataset((30, 9, 10), 96, 6, 901, "10U"))
    root = tmp_path / "ERA5"
    root.mkdir()
    for p, m in [("train", 30), ("val", 9)]:
        np.save(
            root / (p + ".npy"), np.random.default_rng(m).normal(10, 2, (m + 23, 96, 6)).astype("f")
        )
    cold = tmp_path / "cold"
    warm = tmp_path / "warm"
    build(tmp_path, cold, "ERA5", "refined", 901, 6, device="cpu")
    build(tmp_path, warm, "ERA5", "refined", 901, 6, device="cpu", bank=cold)
    for output in (cold, warm):
        meta = read(output / "metadata.json")
        assert meta["rounds"] == [0, 5, 10, 15, 20]
        assert meta["selected"] in meta["rounds"]
        assert meta["F"] == 6
        log = read(output / "selection.json")
        assert list(log["scores"]) == list(map(str, meta["rounds"]))
    for k, t in torch.load(cold / "view.pt", weights_only=True).items():
        assert torch.equal(t, torch.load(warm / "view.pt", weights_only=True)[k])
    assert read(warm / "metadata.json")["expert_source"] == "reused"


def test_equal_builds(tmp_path):
    for build_id, values in enumerate(([0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.3, 0.4, 0.5])):
        for seed, value in enumerate(values, 8011):
            out = tmp_path / "CA" / str(build_id) / "direct" / str(seed)
            out.mkdir(parents=True)
            write(
                out / "config.json",
                {
                    "dataset": "CA",
                    "architecture": "mtgnn",
                    "seed": seed,
                    "epochs": 400,
                    "features": 1,
                    "view": {"build": 1001 + build_id},
                },
            )
            score = {"rmae": value, "rrmse": value * 2}
            write(
                out / "result.json",
                {"best": dict(epoch=5, **score), "test": score, "fit_s": 1, "validation_s": 2},
            )
    (summary,) = summarize(tmp_path)
    assert summary["complete_3x3"]
    assert summary["rmae"] == pytest.approx(0.3)
    assert summary["rrmse_sd"] == pytest.approx(0.2)
    with (tmp_path / "fits.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 9


@pytest.mark.parametrize("arch", ["mtgnn", "stgcn", "gwave", "fgnn"])
def test_optional_forecaster(tmp_path, monkeypatch, arch):
    root = Path(os.environ.get("STPC_BACKBONES", "vendor/STemDist"))
    if not (root / "model/mtgnn.py").exists():
        pytest.skip("Optional upstream models have not been fetched")
    monkeypatch.setitem(DATASETS, "ERA5", Dataset((10, 3, 4), 96, 6, 901, "10U"))
    base = tmp_path / "ERA5"
    base.mkdir()
    for p, m in zip(["train", "val", "test"], [10, 3, 4]):
        np.save(
            base / (p + ".npy"), np.random.default_rng(m).normal(10, 2, (m + 23, 96, 6)).astype("f")
        )
    view = tmp_path / "view"
    build(tmp_path, view, "ERA5", "direct", 901, 6, 0.7, 0.9)
    result = fit(
        tmp_path, tmp_path / "fit", view, arch=arch, epochs=10, device="cpu", backbones=root
    )
    assert result["best"]["epoch"] in (5, 10)
    assert (tmp_path / "fit" / "best.pt").exists()
    assert np.isfinite(result["test"]["rrmse"])
