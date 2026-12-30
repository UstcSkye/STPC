# STPC

**Bi-Dimensional Data Compression for Large-Scale Spatio-Temporal Forecasting**

STPC turns a set of overlapping forecasting windows into a smaller training set that can be reused across forecasters. Each retained time origin is shared by all spatial prototypes. Validation and testing still cover every original location.

| Mode | Training examples | Data used to build the view | Compute |
| --- | --- | --- | --- |
| **STPC-Direct** | Pooled histories and observed, pooled targets | Train | CPU |
| **STPC-Refined** | The same histories and prototype weights, with optional target calibration | Train and validation | CPU and PyTorch, CUDA recommended |

The default retains 10% of time origins and 5% of locations. The resulting 0.5% is a **window–location pair budget**. Serialized size depends on the number of channels, window overlap and downstream metadata.

[Data preparation](docs/data.md) · [Paper experiments](docs/experiments.md) · [Implementation and verification](docs/method.md)

## Try both modes on CPU

Use Python 3.10 or 3.11 in a clean environment. Install a suitable PyTorch build for your machine, then run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m stpc.demo
python -m pytest -q
```

The demo constructs a small synthetic timeline, trains the DLinear experts, performs 20 calibration updates and prints the five validation scores. It needs no benchmark data or external model code. The optional integration tests run once the downstream backbones are installed.

## Reproduce a benchmark run

1. Obtain the [official split archives](docs/data.md) and put the GBA files in `data/raw/GBA/`.
2. Prepare the timeline and build both views. The second command below needs only a CPU. Refined and the forecasting commands use CUDA by default.
3. Install the evaluation backbones and train one MTGNN per view.

```bash
python -m stpc prepare --dataset GBA
python -m stpc build --dataset GBA --mode direct  --seed 0 --replay --out outputs/example/direct
python -m stpc build --dataset GBA --mode refined --seed 0 --replay --out outputs/example/refined
python scripts/fetch_backbones.py
python -m stpc fit --view outputs/example/direct  --arch mtgnn --seed 8011 --out outputs/example/fit-direct
python -m stpc fit --view outputs/example/refined --arch mtgnn --seed 8011 --out outputs/example/fit-refined
```

`--replay` uses the provided training-derived anchor indices for a paired accuracy run. Omit it to fit the anchors from scratch. Both paths recompute the descriptors, routing, prototype weights, time origins, histories and targets. Each command writes to a fresh output directory. For a CPU-only functional check of training, specify `--device cpu` explicitly.

**One calibration rule applies to every dataset and experiment, including RQ2.** Refined evaluates rounds **0, 5, 10, 15 and 20** using identical validation probes. The lowest full-domain validation RRMSE wins. Ties go to the earliest round. Round 0 retains the Direct labels. No downstream predictor enters this decision.

## Paper experiments

Preview a plan without loading data or starting training.

```bash
python -m stpc.experiments rq2 --dataset GBA --first --dry-run
```

| Question | Entry point |
| --- | --- |
| RQ1 · Full-domain utility | `python -m stpc.experiments rq1` |
| RQ2 · Cross-architecture reuse | `python -m stpc.experiments rq2` |
| RQ3 · Component ablations | `python -m stpc.experiments rq3` |
| RQ4 · Cold construction and storage | `python -m stpc.experiments rq4` |
| RQ5 · Repeated training and model selection | `python -m stpc.experiments rq5` and `rq5-hpo` |
| RQ6 · Dense and blocked materialization | `python -m stpc.scale --axis check` and `--axis all` |
| RQ7 · Total budget and allocation | `python -m stpc.experiments rq7-budget` and `rq7-allocation` |

See [the experiment guide](docs/experiments.md) for the full commands, workload sizes, controls, metric definitions and aggregation. The commands reproduce STPC and the indicated original-data controls. External methods reported by other papers remain attributed comparisons. Their training code, raw datasets and published scores are outside this distribution.

## Load a view

```python
from pathlib import Path
import json
import torch

folder = Path("outputs/example/direct")
view = torch.load(folder / "view.pt", map_location="cpu", weights_only=True)
meta = json.loads((folder / "metadata.json").read_text())
print(meta["pairs"], meta["retention"])
for name, tensor in view.items():
    print(name, tuple(tensor.shape))
```

| Key | Shape | Meaning |
| --- | --- | --- |
| `x` | `[B, 12, K, F]` | Normalized prototype histories |
| `y` | `[B, 12, K]` | Normalized future of channel zero |
| `w` | `[1, 1, K]` | Prototype training mass, summing to the original location count |

The reusable package also includes `route.npz`, `metadata.json` and `summary.npy`. Forecasting only needs this package, the requested evaluation splits and the evaluation backbones. Expert checkpoints are separate.

## Source map

| File | Role |
| --- | --- |
| [config.py](stpc/config.py) and [data.py](stpc/data.py) | Benchmark dimensions, seeds, schedules, split reconstruction and normalization |
| [routing.py](stpc/routing.py) and [direct.py](stpc/direct.py) | Response descriptors, anchors, exact routing, ablations and synchronized window extraction |
| [refined.py](stpc/refined.py) | Expert trajectories, differentiable target updates and validation selection |
| [forecast.py](stpc/forecast.py) | MTGNN, Graph WaveNet, STGCN and FourierGNN training and full-site evaluation |
| [experiments.py](stpc/experiments.py), [scale.py](stpc/scale.py) and [summarize.py](stpc/summarize.py) | Experiment grids, measurement and summaries |

## Dependencies and attribution

The forecasting adapter uses the [STemDist benchmark implementation](https://github.com/kbrother/STemDist/tree/c2e96ea60996e7c1081b9b06e470d17c76b883b2). The target calibration code implements DLinear and the CondTSF-style trajectory objective in this package. The [fetch script](scripts/fetch_backbones.py) installs the required upstream predictor modules separately and redirects the evaluation helper import to a local compatibility module. Follow the original terms for upstream code and datasets. The benchmark data and pretrained models are not bundled.
