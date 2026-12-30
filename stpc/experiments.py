"""Expand paper protocols into ordinary build and fit commands, one process per stage."""

import argparse
import shlex
import subprocess
import sys
from itertools import product
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr

from .config import DATASETS, FIT_SEEDS, ROUNDS, SCHEDULES, VARIANTS
from .storage import read, write

MODES = ("direct", "refined")
TASKS = (
    "rq1",
    "rq1-matched",
    "rq2",
    "rq3",
    "rq3-direct",
    "rq4",
    "rq4-single",
    "rq5",
    "rq5-epoch",
    "rq5-hpo",
    "rq7-budget",
    "rq7-allocation",
    "knn",
)
BUDGETS = ((0.1, 0.05), (0.02, 0.05), (0.05, 0.05), (0.1, 0.1), (0.2, 0.1))
ALLOCATIONS = ((0.02, 0.50), (0.05, 0.20), (0.10, 0.10), (0.25, 0.04))
ARCHES = ("gwave", "stgcn", "fgnn")
HPO = list(product((0.003, 0.01, 0.03), (16, 32), (2, 3)))


def cells(task):
    """Return (mode, variant, time fraction, space fraction, neighbor count)."""
    for mode in MODES:
        if task == "rq3-direct" and mode != "direct":
            continue
        if task == "rq7-allocation" and mode != "refined":
            continue
        if task == "knn" and mode != "direct":
            continue
        variants = (
            VARIANTS if task == "rq3-direct" or (task == "rq3" and mode == "refined") else ("full",)
        )
        rates = {"rq7-budget": BUDGETS, "rq7-allocation": ALLOCATIONS}.get(task, ((0.1, 0.05),))
        for v, (t, s), k in product(variants, rates, (1, 2, 4, 8) if task == "knn" else (4,)):
            yield mode, v, t, s, k


def supported(task):
    return {
        "rq1-matched": ("CA", "ERA5", "CAMS"),
        "rq5": ("GBA", "CA"),
        "rq5-hpo": ("GBA",),
        "rq7-budget": ("GBA", "ERA5"),
        "knn": ("GBA",),
    }.get(task, tuple(DATASETS))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--data", type=Path, default=Path("data/ready"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--backbones", type=Path, default=Path("vendor/STemDist"))
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--first",
        action="store_true",
        help="Restrict to the first build and first fit for smoke checks",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without reading data or writing files",
    )
    return p


def job_cost(result):
    return sum(result[k] for k in ("read_s", "fit_s", "validation_s"))


class Plan:
    def __init__(self, args):
        self.args = args
        self.task = args.task
        self.root = args.out / self.task
        self.jobs = 0

    def execute(self, kind, out, options):
        cmd = [
            "-m",
            "stpc",
            kind,
            "--data",
            str(self.args.data),
            "--out",
            str(out),
            "--device",
            self.args.device,
        ]
        for k, v in options.items():
            if v is None or v is False:
                continue
            cmd.append("--" + k.replace("_", "-"))
            if v is not True:
                cmd.append(str(v))
        self.jobs += 1
        print(shlex.join(["python", *cmd]), flush=True)
        if self.args.dry_run:
            return
        marker = "build.json" if kind == "build" else "result.json"
        if not (out / marker).exists():
            subprocess.run([sys.executable, *cmd], check=True)
        if kind == "build":
            meta = read(out / "metadata.json")
            if meta["mode"] == "refined" and tuple(meta["rounds"]) != ROUNDS:
                raise ValueError(f"Incompatible calibration in {out}. Choose a fresh --out.")
        return read(out / marker)

    def materialize(self, folder, c, seed, cell, bank=None):
        mode, v, t, s, k = cell
        multisensor = self.task in ("rq2", "rq4")
        replay = self.task in ("rq1", "rq1-matched", "rq2", "rq3", "rq3-direct") and v in (
            "full",
            "response_hard",
            "segment_random",
        )
        view = folder / "view"
        self.execute(
            "build",
            view,
            {
                "dataset": c,
                "mode": mode,
                "seed": seed,
                "features": DATASETS[c].features if multisensor else 1,
                "variant": v,
                "time_rate": t,
                "space_rate": s,
                "neighbors": k,
                "replay": replay,
                "bank": bank,
            },
        )
        return view

    def train(self, folder, c, view, arch, seed, epochs=None, validation_only=False, hp=None):
        lr, width, layers = hp or (SCHEDULES[arch][c][0], 32, 3)
        return self.execute(
            "fit",
            folder,
            {
                "dataset": c if view is None else None,
                "view": view,
                "seed": seed,
                "arch": arch,
                "epochs": epochs,
                "lr": lr,
                "width": width,
                "layers": layers,
                "validation_only": validation_only,
                "backbones": self.args.backbones,
            },
        )

    def run(self):
        task = self.task
        cities = supported(task)
        if self.args.dataset:
            if self.args.dataset not in cities:
                raise ValueError(f"{task} covers {cities}")
            cities = [self.args.dataset]
        if task == "rq5-hpo":
            return self.hpo()
        for c in cities:
            one = self.args.first or task.startswith("rq5")
            for seed in list(DATASETS[c].seeds)[: 1 if one else 3]:
                base = self.root / c / str(seed)
                bank = None
                for cell in cells(task):
                    mode, v, t, s, k = cell
                    folder = base / f"{mode}_{v}_t{t:g}_s{s:g}_k{k}"
                    view = self.materialize(
                        folder, c, seed, cell, bank if mode == "refined" else None
                    )
                    if mode == "refined" and bank is None:
                        bank = view
                    if task.startswith("rq4"):
                        continue
                    if task.startswith("rq5"):
                        self.workload(folder, c, view)
                        continue
                    arches = ARCHES if task == "rq2" else ("mtgnn",)
                    for arch, m in product(arches, FIT_SEEDS[:1] if self.args.first else FIT_SEEDS):
                        self.train(
                            folder / f"{arch}_{m}",
                            c,
                            view,
                            arch,
                            m,
                            100 if task == "rq1-matched" else None,
                        )
                if task.startswith("rq5"):
                    self.workload(base / "original", c, None)

    def workload(self, folder, c, view):
        micro = self.task == "rq5-epoch"
        seeds = (
            (8011,)
            if micro or self.args.first
            else (FIT_SEEDS if view is None else range(8011, 8016))
        )
        jobs = [
            self.train(
                folder / f"mtgnn_{m}",
                c,
                view,
                "mtgnn",
                m,
                epochs=12 if micro else (400 if c == "GBA" else 100),
                validation_only=micro,
            )
            for m in seeds
        ]
        if self.args.dry_run:
            return
        if micro:
            write(folder / "workload.json", {"mean_epoch_s": mean(jobs[0]["epoch_s"][2:])})
            return
        initial = read(view / "build.json")["ready_s"] if view else jobs[0]["summary_s"]
        cost = mean(map(job_cost, jobs))
        write(
            folder / "workload.json",
            {
                "initial_s": initial,
                "mean_job_s": cost,
                "first_use_s": initial + jobs[0]["job_s"] - (0 if view else jobs[0]["summary_s"]),
                "projected_s": {q: initial + q * cost for q in (1, 5, 10, 20, 50)},
            },
        )

    def hpo(self):
        if self.args.first:
            raise ValueError("Search requires all 12 configurations")
        search = {}
        costs = {}
        for mode in ("original", *MODES):
            folder = self.root / mode
            view = (
                None
                if mode == "original"
                else self.materialize(folder, "GBA", 0, (mode, "full", 0.1, 0.05, 4))
            )
            jobs = [
                self.train(folder / f"trial_{i}", "GBA", view, "mtgnn", 8011, 100, True, hp)
                for i, hp in enumerate(HPO)
            ]
            if self.args.dry_run:
                continue
            search[mode] = [j["best"]["rmae"] for j in jobs]
            costs[mode] = sum(map(job_cost, jobs)) + (
                read(view / "build.json")["ready_s"] if view else jobs[0]["summary_s"]
            )
        if self.args.dry_run:
            print(
                "Then refit the full-data winner and the union of both top-three lists on original GBA, seed 8012."
            )
            return
        ranked = {
            m: sorted(range(len(HPO)), key=lambda i: (values[i], i)) for m, values in search.items()
        }
        ids = sorted({ranked["original"][0], *ranked["direct"][:3], *ranked["refined"][:3]})
        refits = {
            i: self.train(
                self.root / "refit" / str(i), "GBA", None, "mtgnn", 8012, 100, False, HPO[i]
            )
            for i in ids
        }
        summaries = []
        for mode, scores in search.items():
            for k in (1,) if mode == "original" else (1, 3):
                short = ranked[mode][:k]
                winner = min(short, key=lambda i: refits[i]["best"]["rmae"])
                summaries.append(
                    {
                        "mode": mode,
                        "k": k,
                        "shortlist": short,
                        "winner": winner,
                        "test": refits[winner]["test"],
                        "seconds": costs[mode] + sum(job_cost(refits[i]) for i in short),
                        "spearman": float(spearmanr(scores, search["original"]).statistic),
                    }
                )
        write(
            self.root / "hpo.json",
            {"configs": HPO, "validation": search, "ranking": ranked, "results": summaries},
        )


def main():
    plan = Plan(parser().parse_args())
    plan.run()
    print("Fixed build and fit stages", plan.jobs)


if __name__ == "__main__":
    main()
