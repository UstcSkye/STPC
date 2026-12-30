"""Command-line entry point for individual builds and training runs."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from .config import DATASETS, SCHEDULES, VARIANTS
from .data import prepare
from .forecast import fit
from .storage import build


def parser():
    p = ArgumentParser(prog="python -m stpc", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    base = ArgumentParser(add_help=False)
    base.add_argument("--data", type=Path, default=Path("data/ready"))
    prep = commands.add_parser(
        "prepare", parents=[base], help="Unpack official windows into split timelines"
    )
    prep.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    prep.add_argument("--raw", type=Path, default=Path("data/raw"))
    base.add_argument("--out", type=Path, required=True, help="New output directory")
    base.add_argument(
        "--device", default="cuda", help="cuda, cuda:0 or cpu. Direct always runs on CPU."
    )
    b = commands.add_parser("build", parents=[base], help="Materialize one view")
    b.add_argument("--mode", choices=["direct", "refined"], required=True)
    b.add_argument("--dataset", choices=DATASETS, required=True)
    b.add_argument("--seed", type=int, help="Default is the first registered build seed")
    b.add_argument("--features", type=int, choices=[1, 6], default=1)
    b.add_argument("--time-rate", type=float, default=0.1)
    b.add_argument("--space-rate", type=float, default=0.05)
    b.add_argument("--variant", choices=VARIANTS, default="full")
    b.add_argument("--neighbors", type=int, default=4)
    b.add_argument(
        "--replay", action="store_true", help="Use provided 5% anchor indices for paired runs"
    )
    b.add_argument("--bank", type=Path, help="Prior cold Refined directory with matching experts")
    f = commands.add_parser("fit", parents=[base], help="Fit and select a downstream model")
    source = f.add_mutually_exclusive_group(required=True)
    source.add_argument("--view", type=Path, help="A completed build directory")
    source.add_argument("--dataset", choices=DATASETS, help="Train MTGNN on original windows")
    f.add_argument("--seed", type=int, default=8011)
    f.add_argument("--arch", choices=SCHEDULES, default="mtgnn")
    f.add_argument("--epochs", type=int)
    f.add_argument("--lr", type=float)
    f.add_argument("--layers", type=int, default=3)
    f.add_argument("--width", type=int, default=32)
    f.add_argument("--validation-only", action="store_true")
    f.add_argument("--backbones", type=Path, default=Path("vendor/STemDist"))
    return p


def main():
    args = vars(parser().parse_args())
    name = args.pop("command")
    torch.set_num_threads(4)
    if name == "prepare":
        dataset = args["dataset"]
        for c in DATASETS if dataset == "all" else [dataset]:
            prepare(c, args["raw"], args["data"])
    elif name == "build":
        if args["seed"] is None:
            args["seed"] = DATASETS[args["dataset"]].first_seed
        print(build(**args))
    else:
        result = fit(**args)
        print("Best validation", result["best"], "Test", result["test"])


if __name__ == "__main__":
    main()
