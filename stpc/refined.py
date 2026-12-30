"""Optional target calibration with DLinear experts and isolated validation probes."""

import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ROUNDS
from .data import windows
from .routing import chunks

PROBE_SEED = 8011


def decompose(x):
    """Shared temporal decomposition for all sites, x is [windows, 12, sites]."""
    series = x.transpose(1, 2)
    padded = torch.cat(
        (series[..., :1].expand(-1, -1, 12), series, series[..., -1:].expand(-1, -1, 12)), 2
    )
    trend = F.avg_pool1d(padded, 25, 1)
    return series - trend, trend


class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.season = nn.Linear(12, 12)
        self.trend = nn.Linear(12, 12)
        for layer in (self.season, self.trend):
            nn.init.constant_(layer.weight, 1 / 12)

    def forward(self, x):
        season, trend = decompose(x)
        return (self.season(season) + self.trend(trend)).transpose(1, 2)

    def snapshot(self):
        return nn.utils.parameters_to_vector(self.parameters()).detach().cpu().clone()


def student(parts, theta):
    """Functional DLinear so the inner gradient remains differentiable."""
    sw, sb, tw, tb = theta.split((144, 12, 144, 12))
    return (
        F.linear(parts[0], sw.view(12, 12), sb) + F.linear(parts[1], tw.view(12, 12), tb)
    ).transpose(1, 2)


def masked_mse(pred, y):
    valid = y != 0
    return ((pred - y).square() * valid).sum() / valid.sum()


def split_tensors(series, norm, device):
    x, y = windows(series)
    mu, sd = norm
    return (
        torch.tensor((x[..., 0] - mu) / sd, dtype=torch.float32, device=device),
        torch.tensor(np.ascontiguousarray(y), dtype=torch.float32, device=device),
    )


def isolated(device):
    return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])


class ProbeData:
    """Cache only fixed validation quantities. Evaluate in the original batch order."""

    def __init__(self, val, norm, device, batch):
        x, y = split_tensors(val, norm, device)
        self.mu, self.sd = norm
        self.batches = [(x[i], y[i]) for i in chunks(len(y), batch)]
        mean = sum(t.sum() for _, t in self.batches) / sum(
            (t != 0).float().sum() for _, t in self.batches
        )
        self.denom = sum(((t - mean).square() * (t != 0)).sum().item() for _, t in self.batches)
        if not self.denom > 0:
            raise ValueError("Validation needs nonconstant, observed targets")

    @torch.no_grad()
    def score(self, model):
        model.eval()
        total = 0.0
        for x, t in self.batches:
            diff = model(x) * self.sd + self.mu - t
            total += (diff.square() * (t != 0)).sum().item()
        return math.sqrt(total / self.denom)


def experts(train, val, norm, device):
    """Twenty independent initializations from the same seeded stream."""
    x, y = split_tensors(train, norm, device)
    validation = ProbeData(val, norm, device, 256)
    order = np.arange(len(x))
    rng = np.random.RandomState(0)
    bank, curves = [], []
    mu, sd = norm
    with isolated(device):
        torch.random.default_generator.manual_seed(0)
        for _ in range(20):
            model = DLinear().to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.001)
            trajectory = [model.snapshot()]
            scores = []
            for _ in range(10):
                model.train()
                order = order[rng.permutation(len(order))]
                for block in chunks(len(x), 256):
                    idx = order[block]
                    opt.zero_grad()
                    loss = masked_mse(model(x[idx]) * sd + mu, y[idx])
                    loss.backward()
                    opt.step()
                scores.append(validation.score(model))
                trajectory.append(model.snapshot())
            bank.append(torch.stack(trajectory))
            curves.append(scores)
    return torch.stack(bank), curves


def candidates(view, bank, seed, m, device):
    """Run all 20 updates before selection. The history and routing are immutable."""
    if tuple(bank.shape) != (20, 11, 312):
        raise ValueError("Expected 20 complete DLinear trajectories")
    choice = random.Random(seed)
    rng = np.random.RandomState(seed)
    parts = decompose(view["x"][..., 0].to(device))
    y = nn.Parameter(view["y"].to(device).clone())
    step = nn.Parameter(torch.tensor(0.0005, device=device))
    labels = torch.optim.Adam([y], lr=0.001)
    steps = torch.optim.Adam([step], lr=1e-6)
    saved = {0: y.detach().cpu().clone()}
    trace = []
    for i in range(ROUNDS[-1]):
        expert = choice.randrange(len(bank))
        rng.permutation(m)  # Preserve the reference training-loader shuffle stream.
        start = rng.randint(0, 4)
        traj = bank[expert].to(device)
        trace.append({"round": i + 1, "expert": expert, "start": int(start)})
        if i % 3 == 0:
            # The teacher interpolation has no dependence on the unrolled student.
            with torch.no_grad():
                y.copy_(0.99 * y + 0.01 * student(parts, traj[-1]))
        else:
            theta0, target = traj[start], traj[start + 2]
            theta = theta0.clone().requires_grad_(True)
            for _ in range(10):
                loss = F.mse_loss(student(parts, theta), y)
                grad = torch.autograd.grad(loss, theta, create_graph=True)[0]
                theta = theta - step * grad
            denom = F.mse_loss(theta0, target, reduction="sum") / theta.numel()
            objective = (F.mse_loss(theta, target, reduction="sum") / theta.numel()) / denom
            labels.zero_grad()
            steps.zero_grad()
            objective.backward()
            labels.step()
            steps.step()
        if i + 1 in ROUNDS:
            saved[i + 1] = y.detach().cpu().clone()
    return saved, trace


def probe(x, y, validation):
    with isolated(x.device):
        # All parameters are initialized on CPU before moving the model.
        torch.random.default_generator.manual_seed(PROBE_SEED)
        model = DLinear().to(x.device)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        scores = []
        best = math.inf
        weights = None
        for epoch in range(1, 201):
            model.train()
            opt.zero_grad()
            F.mse_loss(model(x), y).backward()
            opt.step()
            if epoch % 10 == 0:
                value = validation.score(model)
                if not math.isfinite(value):
                    raise ArithmeticError("Nonfinite DLinear probe")
                scores.append(value)
                if value < best:
                    best = value
                    weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {"rrmse": best, "epoch": (scores.index(best) + 1) * 10, "curve": scores}, weights


def choose(scores):
    return min(ROUNDS, key=lambda r: (scores[r]["rrmse"], r))


def refine(view, train, val, norm, seed, device, out, bank_file=None):
    timings = {}

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    t0 = clock()
    if bank_file is None:
        bank, curves = experts(train, val, norm[0], device)
        torch.save(bank, out / "experts.pt")
    else:
        bank = torch.load(bank_file, weights_only=True, map_location="cpu")
        curves = None
    t1 = clock()
    states, trace = candidates(view, bank, seed, len(train) - 23, device)
    t2 = clock()
    x = view["x"][..., 0].to(device)
    validation = ProbeData(val, norm[0], device, 128)
    scores, weights = {}, {}
    for r in ROUNDS:
        scores[r], weights[r] = probe(x, states[r].to(device), validation)
    selected = choose(scores)
    torch.save(weights[selected], out / "best_probe.pt")
    timings.update(experts=t1 - t0, updates=t2 - t1, selection=clock() - t2)
    if bank_file is not None:
        timings["expert_load"] = timings.pop("experts")
    log = {
        "expert_seed": 0,
        "expert_validation": curves,
        "probe_seed": PROBE_SEED,
        "scores": scores,
        "selected": selected,
        "trajectory": trace,
    }
    return dict(view, y=states[selected]), log, timings
