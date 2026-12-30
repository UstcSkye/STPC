"""Fit a forecaster on a view, select by validation, then reload for full-domain scoring."""

import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from .config import SCHEDULES
from .data import context, load, normalize, stats, windows
from .refined import masked_mse
from .routing import chunks
from .storage import ASSETS, clock, get_device, read, write


def network(arch, features, n, device, backbones, width=32, layers=3):
    path = Path(backbones).resolve()
    if not (path / "model" / "mtgnn.py").is_file():
        raise FileNotFoundError(
            "Run python scripts/fetch_backbones.py first or specify --backbones."
        )
    sys.path.insert(0, str(path))
    try:
        if arch == "mtgnn":
            from model.mtgnn import gtnet

            net = gtnet(
                True,
                True,
                2,
                n,
                device,
                predefined_A=None,
                use_static_feat=True,
                dropout=0.3,
                subgraph_size=20,
                node_dim=10,
                dilation_exponential=1,
                seq_length=12,
                in_dim=features,
                out_dim=1,
                layers=layers,
                propalpha=0.05,
                tanhalpha=3,
                layer_norm_affline=True,
                ne_dim=32,
                conv_channels=width,
                residual_channels=width,
            )
        elif arch == "stgcn":
            from model.stgcn.stgcn import STGCN

            net = STGCN(features, 12, 12, n, True, ne_dim=32)
        elif arch == "gwave":
            from model.gwave.gwave import gwnet

            net = gwnet(device, n, in_dim=features, out_dim=12, use_model=True, ne_dim=32)
        elif arch == "fgnn":
            from model.fgnn.fgnn import FGN

            net = FGN(pre_length=12, embed_size=128, seq_length=12, hidden_size=256)
        else:
            raise ValueError(arch)
    finally:
        sys.path.pop(0)
    return net.to(device)


def predict(net, arch, x):
    if arch in ("mtgnn", "gwave"):
        return net(x.transpose(1, 3)).squeeze(-1)
    if arch == "stgcn":
        return net(x.transpose(1, 2)).transpose(1, 2)
    return net(x[..., 0]).transpose(1, 2)


def bounded_norm():
    # CUDA kernels can exceed their grid limit for very large batches of sites.
    # Only split the independent dimension. The normalized axes remain intact.
    original = nn.LayerNorm.forward

    def forward(self, t):
        if t.ndim == 3 and len(self.normalized_shape) == 2 and t.shape[0] > 65535:
            return torch.cat([original(self, v) for v in t.split(32768)])
        return original(self, t)

    return patch.object(nn.LayerNorm, "forward", forward)


def split(a, norm):
    x, y = windows(a)
    return normalize(x, norm), np.ascontiguousarray(y)


def tensor(a, device):
    return torch.as_tensor(a, device=device, dtype=torch.float32)


@torch.no_grad()
def evaluate(net, arch, pair, summary, norm, order=None):
    net.eval()
    device = summary.device
    if arch != "fgnn":
        net.embed_forward(summary)
    x, y = pair
    batch = 1 if arch == "fgnn" else 8
    mt = arch == "mtgnn"
    mu, sd = norm[0]
    if mt:
        total = count = 0
        for i in chunks(len(y), batch):
            t = tensor(y[i], device)
            total = total + t.sum()
            count = count + (t != 0).float().sum()
        mean = total / count
    else:
        mean = y.sum(dtype="d") / np.count_nonzero(y)
    sums = np.zeros(4)
    if order is not None:
        inverse = np.argsort(order)
    for i in chunks(len(y), batch):
        a = tensor(x[i], device)
        t = tensor(y[i], device)
        p = (
            predict(net, arch, a[:, :, order, :])[:, :, inverse]
            if order is not None
            else predict(net, arch, a)
        )
        if p.shape != t.shape:
            raise ValueError(f"Forecast {p.shape} and target {t.shape} differ")
        err = (p * sd + mu - t) * (t != 0)
        ref = (t - mean) * (t != 0)
        for j, v in enumerate((err.abs(), ref.abs(), err.square(), ref.square())):
            sums[j] += v.sum(dtype=torch.float32 if mt and j < 2 else torch.float64).item()
    if not np.isfinite(sums).all() or min(sums[1], sums[3]) <= 0:
        raise ArithmeticError("Invalid forecast or constant targets")
    return {"rmae": float(sums[0] / sums[1]), "rrmse": float(np.sqrt(sums[2] / sums[3]))}


def compressed_epoch(net, arch, opt, x, y, w, rank, nm):
    b, _, k, _ = x.shape
    size = round(k / 4)
    order = list(range(k))
    random.shuffle(order)
    batch = 8 if arch == "fgnn" else b
    for group in range(4):
        idx = order[group * size : (group + 1) * size if group < 3 else k]
        if not idx:
            raise ValueError("Need four nonempty prototype groups")
        if rank is not None:
            idx.sort(key=lambda j: rank[j])
        weights = w[:, :, idx]
        weights = (
            weights / weights.sum() * size if arch == "mtgnn" else weights * size / weights.sum()
        )
        if arch != "fgnn":
            net.embed_forward(nm[idx])
        opt.zero_grad()
        for sl in chunks(b, batch):
            diff = predict(net, arch, x[sl, :, idx, :]) - y[sl, :, idx]
            ((diff.square() * weights).mean() * ((sl.stop - sl.start) / b)).backward()
        opt.step()


def original_epoch(net, opt, pair, summary, norm, batch):
    x, y = pair
    mu, sd = norm[0]
    order = np.random.permutation(len(x))
    for sl in chunks(len(x), batch):
        idx = order[sl]
        net.embed_forward(summary)
        preds = predict(net, "mtgnn", tensor(x[idx], summary.device))
        opt.zero_grad()
        masked_mse(preds * sd + mu, tensor(y[idx], summary.device)).backward()
        opt.step()


def fit(
    data,
    out,
    view=None,
    dataset=None,
    seed=8011,
    arch="mtgnn",
    epochs=None,
    lr=None,
    layers=3,
    width=32,
    device="cuda",
    backbones="vendor/STemDist",
    validation_only=False,
):
    device = get_device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = Path(out)
    start = clock(device)
    order = rank = None
    summary_s = 0.0
    if view is not None:
        view = Path(view)
        meta = read(view / "metadata.json")
        dataset = meta["dataset"]
        features = 1 if arch == "fgnn" else meta["F"]
        norm = meta["normalization"][:features]
        snapshot = torch.load(view / "view.pt", map_location="cpu", weights_only=True)
        x = snapshot["x"][..., :features].to(device)
        y = snapshot["y"].to(device)
        w = snapshot["w"].to(device)
        nm = x.mean(0).transpose(0, 1).reshape(meta["K"], 12 * features)
        raw_summary = np.load(view / "summary.npy").reshape(meta["N"], 12, meta["F"])[
            ..., :features
        ]
        summary = tensor(raw_summary.reshape(meta["N"], -1), device)
        if arch == "fgnn" and dataset in ("GBA", "GLA"):
            order = np.array(read(ASSETS / (dataset + "_order.json")))
            with np.load(view / "route.npz") as routing:
                rank = order.argsort()[routing["anchors"]]
    else:
        if not dataset or arch != "mtgnn":
            raise ValueError("Original data requires a dataset and MTGNN")
        features = 1
        train = load(data, dataset, "train", features)
        norm = stats(train)
        raw = context(train, norm)
        summary_s = clock(device) - start
        summary = tensor(raw, device)
        full = split(train, norm)
        meta = {
            "dataset": dataset,
            "mode": "original",
            "variant": "full",
            "build": None,
            "B": len(full[0]),
            "K": len(raw),
            "F": 1,
        }
    read_s = clock(device) - start - summary_s
    val = split(load(data, dataset, "val", features), norm)
    default_lr, default_epochs = SCHEDULES[arch][dataset]
    lr = default_lr if lr is None else lr
    epochs = default_epochs if epochs is None else epochs
    step = 5 if arch in ("mtgnn", "gwave") else 10
    if epochs < step or lr <= 0:
        raise ValueError("Need a positive learning rate and at least one validation")
    net = network(arch, features, len(summary), device, backbones, width, layers)
    metric = "rmae" if arch == "mtgnn" else "rrmse"
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "dataset": dataset,
        "seed": seed,
        "architecture": arch,
        "lr": lr,
        "epochs": epochs,
        "width": width,
        "layers": layers,
        "validation_only": validation_only,
        "validation_interval": step,
        "device": device.type,
        "features": features,
        "view": meta,
        "normalization": norm,
        "selection": metric,
    }
    write(out / "config.json", config)
    curve = []
    costs = []
    peak = {"train": 0.0, "validation": 0.0}

    def reset_peak():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def measure(phase):
        if device.type == "cuda":
            peak[phase] = max(peak[phase], torch.cuda.max_memory_allocated(device) / 2**20)

    best = None
    checkpoint_s = validation_s = 0.0
    with bounded_norm():
        for epoch in range(1, epochs + 1):
            net.train()
            reset_peak()
            t = clock(device)
            if view is None:
                original_epoch(net, opt, full, summary, norm, 32 if dataset == "GBA" else 8)
            else:
                compressed_epoch(net, arch, opt, x, y, w, rank, nm)
            costs.append(clock(device) - t)
            measure("train")
            if epoch % step:
                continue
            reset_peak()
            t = clock(device)
            current = dict(epoch=epoch, **evaluate(net, arch, val, summary, norm, order))
            validation_s += clock(device) - t
            measure("validation")
            curve.append(current)
            if best is None or current[metric] < best[metric]:
                t = clock(device)
                best = current
                torch.save(net.state_dict(), out / "best.tmp")
                (out / "best.tmp").replace(out / "best.pt")
                checkpoint_s += clock(device) - t
            write(out / "curve.json", curve)
            print(current, flush=True)
        test = None
        t = clock(device)
        if not validation_only:
            net.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
            test = evaluate(
                net, arch, split(load(data, dataset, "test", features), norm), summary, norm, order
            )
        test_s = clock(device) - t
    result = {
        "best": best,
        "test": test,
        "fit_s": sum(costs) + checkpoint_s,
        "validation_s": validation_s,
        "read_s": read_s,
        "checkpoint_s": checkpoint_s,
        "test_s": test_s,
        "summary_s": summary_s,
        "epoch_s": costs,
        "peak_mib": peak,
        "job_s": clock(device) - start,
    }
    write(out / "result.json", result)
    return result
