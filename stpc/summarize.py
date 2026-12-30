"""Produce per-fit, per-build and equally weighted aggregate tables from one experiment."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .storage import read


def export(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average(rows):
    return {key: mean(row[key] for row in rows) for key in ("rmae", "rrmse")}


def summarize(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    cells = defaultdict(list)
    results = []
    builds = []
    for path in sorted(root.rglob("build.json")):
        m = read(path.parent / "metadata.json")
        b = read(path)
        builds.append(
            dict(
                dataset=m["dataset"],
                setting=path.parent.parent.name,
                build=m["build"],
                channels=m["F"],
                B=m["B"],
                K=m["K"],
                retention=m["retention"],
                coverage=m["timestamp_coverage"],
                target_coverage=m["target_coverage"],
                selected=m.get("selected"),
                replay=m["replay"],
                experts=m.get("expert_source", "none"),
                **b,
            )
        )
    export(root / "builds.csv", builds)
    for path in sorted(root.rglob("result.json")):
        r = read(path)
        cfg = read(path.parent / "config.json")
        if r["test"] is None:
            continue
        v = cfg["view"]
        if v["build"] is None:
            continue
        key = (
            cfg["dataset"],
            path.parent.parent.name,
            cfg["architecture"],
            cfg["epochs"],
            cfg["features"],
        )
        row = dict(
            dataset=key[0],
            setting=key[1],
            architecture=key[2],
            epochs=key[3],
            channels=key[4],
            build=v["build"],
            seed=cfg["seed"],
            best_epoch=r["best"]["epoch"],
            val_rmae=r["best"]["rmae"],
            val_rrmse=r["best"]["rrmse"],
            fit_s=r["fit_s"],
            validation_s=r["validation_s"],
            **r["test"],
        )
        cells[key, v["build"]].append(row)
        results.append(row)
    export(root / "fits.csv", results)
    groups = defaultdict(list)
    per_build = []
    for (key, seed), fits in cells.items():
        seeds = sorted(f["seed"] for f in fits)
        if len(seeds) != len(set(seeds)):
            raise ValueError("Duplicate training seed in cell")
        row = dict(
            dataset=key[0],
            setting=key[1],
            architecture=key[2],
            epochs=key[3],
            channels=key[4],
            build=seed,
            fits=len(fits),
            seeds=" ".join(map(str, seeds)),
            **average(fits),
        )
        groups[key].append(row)
        per_build.append(row)
    export(root / "per_build.csv", per_build)
    rows = []
    for key, group in groups.items():
        out = {
            "dataset": key[0],
            "setting": key[1],
            "architecture": key[2],
            "epochs": key[3],
            "channels": key[4],
            "builds": len(group),
            "fits": sum(r["fits"] for r in group),
            "complete_3x3": len(group) == 3 and all(r["seeds"] == "8011 8012 8013" for r in group),
        }
        for metric, val in average(group).items():
            out[metric] = val
            out[metric + "_sd"] = stdev(r[metric] for r in group) if len(group) > 1 else None
        rows.append(out)
    export(root / "summary.csv", rows)
    timings = defaultdict(list)
    for path in sorted(root.rglob("scale.json")):
        m = read(path)
        timings[m["T"], m["N"], m["F"], m["mode"]].append(m)
    export(
        root / "scaling.csv",
        [
            {
                "T": t,
                "N": n,
                "F": f,
                "mode": mode,
                "runs": len(cell),
                "mean_s": mean(i["seconds"] for i in cell),
                "sd_s": stdev(i["seconds"] for i in cell) if len(cell) > 1 else None,
                "peak_mib": max(i["host_peak_mib"] for i in cell),
                "distance_tile_bytes": cell[0]["distance_tile_bytes"],
            }
            for (t, n, f, mode), cell in timings.items()
        ],
    )
    print(
        f"{len(builds)} builds, {len(results)} scored view fits, {len(rows)} accuracy cells, "
        f"{len(timings)} scaling cells"
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Output folder of a single task, e.g. outputs/rq1")
    summarize(p.parse_args().root)
