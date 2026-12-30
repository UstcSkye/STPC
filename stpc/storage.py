"""Portable training views, construction timers and result files."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from .config import DATASETS
from .data import context, load
from .direct import direct
from .refined import refine

ASSETS = Path(__file__).parent / "assets"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def peak_mib():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def get_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Request --device cpu explicitly for a CPU run.")
        if device.index is None:
            device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Use cuda or cpu")
    return device


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def frozen(name, seed):
    return read(ASSETS / "anchors.json")[f"{name}_{seed}"]


def build(
    data,
    out,
    dataset,
    mode,
    seed,
    features=1,
    time_rate=0.1,
    space_rate=0.05,
    variant="full",
    neighbors=4,
    replay=False,
    device="cuda",
    bank=None,
):
    if mode not in ("direct", "refined"):
        raise ValueError(mode)
    if bank and mode != "refined":
        raise ValueError("Expert reuse requires Refined")
    if replay and space_rate != 0.05:
        raise ValueError("Frozen anchors require 5% spatial retention")
    device = get_device(device if mode == "refined" else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = clock(device)
    train = np.ascontiguousarray(load(data, dataset, "train", features))
    anchors = frozen(dataset, seed) if replay else None
    t = clock(device)
    view, spatial, meta = direct(
        train, seed, time_rate, space_rate, variant, neighbors, anchors=anchors
    )
    meta.update(
        dataset=dataset,
        mode=mode,
        replay=replay,
        target=DATASETS[dataset].target,
        history=12,
        horizon=12,
    )
    stages = meta["stages"]
    stages["read"] = t - start
    if mode == "refined":
        t = clock(device)
        val = load(data, dataset, "val", features)
        stages["read_validation"] = clock(device) - t
        bank_file = None
        if bank:
            source = read(Path(bank) / "metadata.json")
            if (source["dataset"], source["build"], source["normalization"][0]) != (
                dataset,
                seed,
                list(meta["normalization"][0]),
            ):
                raise ValueError("Reuse the same training snapshot, dataset and build seed")
            bank_file = Path(bank) / "experts.pt"
        meta["expert_source"] = "reused" if bank else "fresh"
        view, log, times = refine(
            view, train, val, meta["normalization"], seed, device, out, bank_file
        )
        stages.update(times)
        meta.update(selected=log["selected"], rounds=list(log["scores"]))
        write(out / "selection.json", log)
    t = clock(device)
    torch.save(view, out / "view.pt")
    np.savez(out / "route.npz", **spatial)
    write(out / "metadata.json", meta)
    done = clock(device)
    build_peak = peak_mib()
    # Keep the downstream location encoder's train-only side information separate.
    summary = context(train, meta["normalization"])
    np.save(out / "summary.npy", summary)
    ready = clock(device)
    result = {
        "seconds": done - start,
        "write_s": done - t,
        "summary_s": ready - done,
        "ready_s": ready - start,
        "host_peak_mib": build_peak,
        "device": device.type,
        "gpu_peak_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else 0,
        "tensor_bytes": sum(a.numel() * a.element_size() for a in view.values()),
        "view_bytes": (out / "view.pt").stat().st_size,
        "raw_float32_bytes": train.size * 4,
        "package_bytes": sum(
            (out / p).stat().st_size
            for p in ("view.pt", "route.npz", "summary.npy", "metadata.json")
        ),
        "train_bytes": int(train.nbytes),
    }
    reloaded = torch.load(out / "view.pt", map_location="cpu", weights_only=True)
    for k, v in view.items():
        if not torch.equal(v, reloaded[k]) or not torch.isfinite(v).all():
            raise ValueError(f"Invalid tensor {k}")
    write(out / "build.json", result)
    return result
