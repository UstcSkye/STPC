"""CPU scaling experiments. Run each configuration in a fresh process for peak RSS."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import load
from .direct import direct
from .routing import chunks
from .storage import frozen, peak_mib, write

AXES = {
    "N": [2048, 4096, 8192, 16384, 32768, 65536],
    "T": [1024, 4096, 16384, 65536, 262144, 1048576],
    "F": [1, 3, 6, 12],
}


def generate(T, N, F, seed):
    """Regional phase, site-dependent amplitude and a moving front."""
    rng = np.random.default_rng(seed)
    a = np.empty((T, N, F), dtype="f")
    phase = 2 * np.pi * (np.arange(N, dtype="f") / N)
    gain = rng.uniform(0.8, 1.2, N).astype("f")
    for sl in chunks(T, 512):
        t = np.arange(sl.start, sl.stop, dtype="d")[:, None]
        flow = (
            2.5
            + np.sin(2 * np.pi * t / 96 + phase)
            + 0.25 * np.sin(2 * np.pi * t / 672 + 3 * phase)
            + 0.65 * np.maximum(np.cos(2 * np.pi * t / 55 - 5 * phase), 0) ** 6
        ) * gain
        for i in range(F):
            a[sl, :, i] = (
                flow * (1 + 0.03 * i)
                + 0.1 * np.cos(t / 10 + phase + i)
                + 0.04 * rng.standard_normal(flow.shape, dtype="f")
            )
        v = a[sl, :, 0]
        v[rng.random(v.shape, dtype="f") < 0.01] = 0
    return a


def compare(data, city):
    seed = 0 if city == "GBA" else 1001
    a = load(data, city, "train", 1)
    anchors = frozen(city, seed)
    v, r, _ = direct(a, seed, blocked=True, anchors=anchors)
    u, q, _ = direct(a, seed, blocked=False, anchors=anchors)
    for k in v:
        torch.testing.assert_close(v[k], u[k], rtol=0, atol=0)
    for k in r:
        np.testing.assert_array_equal(r[k], q[k])
    print(city, "Dense and blocked tensors and routing agree")


def cases(axis):
    seen = set()
    for key, values in AXES.items():
        if axis != "all" and key != axis:
            continue
        for value in values:
            dims = {"T": 1024, "N": 2048, "F": 1}
            dims[key] = value
            shape = tuple(dims.values())
            if shape in seen:
                continue
            seen.add(shape)
            for mode in ("dense", "blocked") if key == "N" else ("blocked",):
                for seed in range(3):
                    yield (*shape, mode, seed)


def measure(out, T, N, F, mode, seed):
    out.mkdir(parents=True)
    train = generate(T, N, F, 20261225 + seed)
    t = time.perf_counter()
    view, route, info = direct(train, seed, blocked=mode == "blocked")
    np.savez(out / "route.npz", **route)
    torch.save(view, out / "view.pt")
    elapsed = time.perf_counter() - t
    peak = peak_mib()
    saved = torch.load(out / "view.pt", map_location="cpu", weights_only=True)
    for key in view:
        torch.testing.assert_close(view[key], saved[key], rtol=0, atol=0)
    k = info["K"]
    workspace = 8 * (N * k if mode == "dense" else min(N, 1024) * min(k, 128))
    write(
        out / "scale.json",
        dict(
            T=T,
            mode=mode,
            seconds=elapsed,
            host_peak_mib=peak,
            distance_tile_bytes=workspace,
            view_bytes=(out / "view.pt").stat().st_size,
            **info,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/rq6"))
    p.add_argument("--data", type=Path, default=Path("data/ready"))
    p.add_argument("--axis", choices=[*AXES, "all", "check"], default="check")
    p.add_argument("--case", nargs=5, metavar=("T", "N", "F", "MODE", "SEED"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.case:
        t, n, f, mode, seed = args.case
        if mode not in ("dense", "blocked"):
            p.error("Specify dense or blocked")
        if not args.dry_run:
            measure(args.out, int(t), int(n), int(f), mode, int(seed))
    elif args.axis == "check":
        for c in ("GBA", "CA"):
            if not args.dry_run:
                compare(args.data, c)
    else:
        for case in cases(args.axis):
            dest = args.out / "_".join(map(str, case))
            print(dest, flush=True)
            if not args.dry_run and not (dest / "scale.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "stpc.scale",
                        "--out",
                        str(dest),
                        "--case",
                        *map(str, case),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
