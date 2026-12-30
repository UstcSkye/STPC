# Reproducing the STPC experiments

Start with the [data guide](data.md). Run each command from the repository root. An individual `build` or `fit` writes to a new directory. A grid uses `outputs/<task>/` and reuses stages with completed result files. Use a distinct `--out` for another data snapshot, model revision or device. If a process stops mid-stage, move that incomplete stage directory aside before resuming the same grid. Keep the rest of the output tree in place.

The forecasting runs require the six model modules from the pinned STemDist snapshot. Install them once with `python scripts/fetch_backbones.py`. For an offline installation from a local copy of the pinned tree, use `python scripts/fetch_backbones.py --source path/to/STemDist`. The helper reads only the model modules listed in the script. Construction has no dependency on that checkout.

## Planning a run

```bash
python -m stpc.experiments rq1 --dataset GBA --first --dry-run
python -m stpc.experiments rq1 --dataset GBA --first
python -m stpc.summarize outputs/rq1
```

The first command prints the plan. The second runs **one build per mode and one fit per build at the full epoch budget**. Removing `--first` expands to all registered seeds. Omit `--dataset` to run every applicable dataset. Use `--data`, `--out`, `--device` and `--backbones` to set local paths and the PyTorch device. The grid executes sequentially in fresh processes. The counts below describe complete grids before reuse.

| Task | View builds | Downstream jobs | Scope |
| --- | ---: | ---: | --- |
| `rq1` | 30 | 90 | Both modes, MTGNN |
| `rq1-matched` | 18 | 54 | Shorter matched schedule on CA, ERA5 and CAMS |
| `rq2` | 30 | 270 | Three forecasters per view and training seed |
| `rq3` | 90 | 270 | Direct, Refined and four calibrated ablations |
| `rq3-direct` | 75 | 225 | Optional uncalibrated ablations including the Direct control |
| `rq4` | 30 | 0 | Cold builds with all source channels |
| `rq4-single` | 30 | 0 | Target-only cold builds |
| `rq5` | 4 | 26 | Repeated training on GBA and CA |
| `rq5-epoch` | 10 | 15 | Per-epoch cost across all five datasets |
| `rq5-hpo` | 2 | 36 + shared refits | GBA model selection |
| `rq7-budget` | 60 | 180 | Five pair budgets on GBA and ERA5 |
| `rq7-allocation` | 60 | 180 | Four allocations at 1% on all five datasets |
| `knn` | 12 | 36 | GBA Direct neighborhood size |

## RQ1 · Full-domain utility

```bash
python -m stpc.experiments rq1
python -m stpc.experiments rq1-matched
python -m stpc.summarize outputs/rq1
python -m stpc.summarize outputs/rq1-matched
```

Use one input channel, MTGNN, Adam at 0.01, and 400 epochs. The matched run uses 100 epochs for CA, ERA5 and CAMS. Select the lowest validation RMAE every five epochs, reload that checkpoint and score both errors across all sites. The two schedules have separate result trees.

## RQ2 · Cross-architecture reuse

```bash
python -m stpc.experiments rq2
python -m stpc.summarize outputs/rq2
```

Each dataset, build seed and mode produces one view. All three forecasters reuse its origins, prototype weights and selected targets. Each **Refined** build uses the same five candidates **0, 5, 10, 15, 20**. Weather views store six channels. Graph WaveNet and STGCN consume all six. FourierGNN slices the target history from the same file. For GBA and GLA, FourierGNN sorts locations in Morton order and reverses the permutation before scoring.

| Model | GBA | GLA | CA | ERA5 | CAMS | Validation interval |
| --- | --- | --- | --- | --- | --- | ---: |
| Graph WaveNet | .003 / 400 | .01 / 300 | .01 / 400 | .003 / 400 | .01 / 400 | 5 |
| STGCN | .001 / 300 | .001 / 300 | .001 / 300 | .001 / 300 | .001 / 300 | 10 |
| FourierGNN | .003 / 500 | .003 / 500 | .003 / 500 | .003 / 100 | .001 / 100 | 10 |

Entries give Adam learning rate / epochs. All three select the lowest validation RRMSE. Each predictor starts from its own fresh initialization. Calibration uses a separate DLinear probe and never sees a downstream test score.

## RQ3 · Component ablations

```bash
python -m stpc.experiments rq3
python -m stpc.summarize outputs/rq3
```

The calibrated variants share a bank with the complete Refined view for that build. Paired methods share the downstream seeds. The comparison of full Direct and full Refined isolates calibration.

| Variant | Change |
| --- | --- |
| `kmeans_mean` | Lloyd K-means on historical series, uniform member means and cluster-size weights |
| `response_hard` | Fixed response anchors, nearest-anchor assignment and uniform member means |
| `history_soft` | Remove the conditional future block and refit anchors and soft assignments |
| `segment_random` | Keep the response routing and sample one origin uniformly in each temporal segment |

For a separate study with zero calibration throughout, use `python -m stpc.experiments rq3-direct`. This optional grid includes a complete Direct reference. It does not imply that all optional runs have been evaluated.

## RQ4 · Construction and storage

```bash
python -m stpc.experiments rq4
python -m stpc.summarize outputs/rq4
python -m stpc.experiments rq4-single --dataset ERA5
python -m stpc.experiments rq4-single --dataset CAMS
python -m stpc.summarize outputs/rq4-single
```

The three traffic datasets already use one channel in `rq4`. The two extra commands give the univariate weather comparison. Each cold run fits new anchors. Refined trains its own bank. Use one process per device and fixed CPU thread settings. Record the hardware and library versions with your measurements.

`build.json` reports elapsed seconds from reading the prepared training timeline through writing the view, route and metadata. Refined includes expert training, all updates, validation probes and selection. The timer synchronizes CUDA. Site-summary construction is recorded separately. `ready_s` includes this extra step. Verification by reload is outside both timers. `metadata.json` contains the stage breakdown. `builds.csv` lists peak host RSS, peak CUDA allocation, actual pair retention, tensor bytes, serialized view bytes, reusable package bytes and two raw-data denominators. Use `raw_float32_bytes` for the distinct float32 timeline comparison. `train_bytes` preserves the actual prepared dtype. Expert banks, probe checkpoints and diagnostics are excluded from the training package.

For a warm build, point `--bank` to a matching cold Refined view folder. Keep the dataset snapshot and build seed fixed.

```bash
python -m stpc build --mode refined --dataset GBA --seed 0 --out outputs/cold
python -m stpc build --mode refined --dataset GBA --seed 0 --bank outputs/cold --out outputs/warm
```

## RQ5 · Reuse and model selection

```bash
python -m stpc.experiments rq5
python -m stpc.experiments rq5-epoch
python -m stpc.experiments rq5-hpo
```

The workload uses one materialization per mode. GBA uses 400 epochs and CA uses 100. For each city there are five jobs per view (8011–8015) and three with original data (8011–8013). `workload.json` reports first use through the first test and forecasts the sequential cost of 1, 5, 10, 20 and 50 read/fit/validate jobs. The epoch experiment averages ten training epochs after two warm-up epochs and excludes validation time from that average.

The search crosses three learning rates (0.003, 0.01, 0.03), two widths (16, 32) and two depths (2, 3). All 36 search jobs use seed 8011 for 100 epochs and validation only. The full-data winner and the union of the two compressed top-three shortlists are refitted on original GBA with seed 8012 for 100 epochs. Each unique configuration runs once. Each strategy is charged for its own shortlist. The ranking and final selection use validation RMAE. `hpo.json` reports the search scores, rank correlation, shortlist, chosen configuration, time and test errors. The complete search is required, so this task has no `--first` option.

## RQ6 · Scalability

```bash
python -m stpc.scale --axis check
python -m stpc.scale --axis all --dry-run
python -m stpc.scale --axis all
python -m stpc.summarize outputs/rq6
```

`check` compares dense and blocked routing on GBA and CA. `all` runs 60 synthetic builds across three seeds after deduplicating shared base cases. Independent sweeps vary locations (2,048–65,536), timestamps (1,024–1,048,576) and features (1, 3, 6, 12). The largest input alone occupies 8 GiB. Dense sorting, output tensors and intermediate arrays need additional memory. Use `--axis N`, `--axis T` or `--axis F` for a subset. For a small functional check, run `python -m stpc.scale --case 1024 2048 1 blocked 0 --out outputs/small-scale`. Each measurement excludes synthesis and includes serialization. The distance tile size and process peak RSS are separate memory measures.

## RQ7 · Budget and calibration

```bash
python -m stpc.experiments rq7-budget
python -m stpc.experiments rq7-allocation
python -m stpc.summarize outputs/rq7-budget
python -m stpc.summarize outputs/rq7-allocation
python -m stpc.experiments knn
```

The budget sweep uses both modes at time/space percentages 2/5, 5/5, 10/5, 10/10 and 20/10. The allocation sweep uses Refined at 2/50, 5/20, 10/10 and 25/4. Both train single-channel MTGNN for 400 epochs. Within a sweep the first Refined build supplies the bank for that dataset and seed. The additional neighborhood experiment varies the soft routing support on GBA Direct over 1, 2, 4 and 8 anchors per site. One retained neighbor still yields a distance-weighted prototype.

## Scoring and aggregation

A completed fit writes `config.json`, `curve.json`, `best.pt` and `result.json`. Predictions return to physical units. For all nonzero target entries in one evaluation split, let `m` be their global mean. RMAE is the sum of absolute prediction errors divided by the sum of absolute deviations from `m`. RRMSE is the square root of the analogous ratio of squared sums. Lower is better.

Run `python -m stpc.summarize outputs/<task>` on one experiment tree at a time. `fits.csv` records each scored view fit, `per_build.csv` averages the three common training seeds 8011, 8012 and 8013, and `summary.csv` gives equally weighted means and sample standard deviations across independent builds. Only rows marked `complete_3x3` contain all nine fits. Partial rows retain their counts and should be interpreted separately. Dedicated workload, search and scalability outputs use the protocols above.
