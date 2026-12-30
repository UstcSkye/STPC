"""Try both modes on a tiny synthetic timeline without a GPU or external files."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .direct import direct
from .refined import refine


def main():
    torch.set_num_threads(1)
    t = np.arange(240)[:, None]
    site = np.arange(120)[None, :]
    data = 8 + np.sin(t / 5 + site / 11) + 0.3 * np.cos(t / 12 - site / 7)
    a = (data + np.random.default_rng(0).normal(0, 0.8, data.shape)).astype("f")[..., None]
    train, val = a[:172], a[172:]
    view, _, info = direct(train, 0)
    print("STPC-Direct", {k: tuple(v.shape) for k, v in view.items()})
    with TemporaryDirectory() as tmp:
        calibrated, selection, _ = refine(
            view, train, val, info["normalization"], 0, torch.device("cpu"), Path(tmp)
        )
    print("STPC-Refined")
    for r, row in selection["scores"].items():
        print(f"round {r:2d}   validation RRMSE {row['rrmse']:.6f}")
    print("Selected round", selection["selected"])
    for k in ("x", "w"):
        assert torch.equal(view[k], calibrated[k])
    print("Mean absolute target change", float((view["y"] - calibrated["y"]).abs().mean()))


if __name__ == "__main__":
    main()
