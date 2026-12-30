# Implementation and verification

## Direct construction

Let `M` be the number of legal training origins, `N` the site count and `F` the number of history channels. With time and space fractions `r_t` and `r_s`, the builder takes `B = round(M r_t)` and `K = round(N r_s)` independently. The actual budget is `B K / (M N)`.

1. **Describe each site.** The last target-channel reading in a history gives its level. The difference between the last and first three-step means gives its trend. Use nonzero observations at these six positions and take every 16th eligible window–site pair in time-major order to estimate shared tertiles. The resulting nine states condition the historical profiles and future changes. Responses use leads 1, 6 and 12 within the training split only.
2. **Fit anchors.** Shrink each state mean toward the pooled state mean with 10 pseudo-observations. Standardize the 126 history features and 27 response features separately, floor each coordinate scale at `1e-5` and divide each block by the square root of its width. Fit mini-batch K-means with batch size 512, three initializations and at most 50 iterations. Select the member nearest each occupied center, then fill any missing slots by decreasing residual distance.
3. **Compute two normalizations.** Keep four nearest anchors by squared Euclidean distance. Preserve self-assignment and resolve equal distances by anchor order. Temperature is the median positive gap between the two closest squared distances, with a fallback of 1. For a retained edge, affinity is `exp(−distance / temperature)`. Row normalization over anchors allocates a site's unit mass and defines the prototype training weight. Normalization over sites contributing to the same anchor gives its trajectory pooling weights. These normalizations use the same unnormalized affinity.
4. **Select synchronized windows.** Round `B` evenly spaced origins spanning the first through last legal start. Apply the sparse pooling matrix to every channel, normalize using original training-history statistics, and extract twelve historical steps and twelve target-channel futures. The same origins and support apply to every feature.

The implementation stores the pooling matrix in compressed sparse row format. The full and blocked distance calculations share tie-breaking rules. Dense mode exists for equivalence checks and workspace measurements. Three small index files are bundled under `stpc/assets`, all tied to the original benchmark site order: `anchors.json` holds training-derived 5% anchor indices used only when `--replay` is passed for paired accuracy checks across clustering library versions (omitting `--replay` fits anchors from scratch), while `GBA_order.json` and `GLA_order.json` store deterministic Morton (Z-order) permutations computed solely from static sensor coordinates—independent of traffic observations and labels—used only by the FourierGNN adapter on GBA and GLA and inverted prior to scoring.

## Optional calibration

The fixed training bank has 20 univariate DLinear trajectories, each initialized and trained for ten epochs in a stream seeded with 0. Each epoch shuffles the training windows, uses mini-batches of 256 and minimizes masked squared error in physical units with Adam at 0.001. The saved trajectory includes initialization. Each DLinear uses a length-25 moving average with replicated endpoints and shared linear seasonality and trend heads.

Every build draws a trajectory per update using its construction seed. For zero-based update indices divisible by three, interpolate the targets toward the final teacher predictions with weight 0.01. On the other updates, start from an expert checkpoint in epochs 0–3 and take ten differentiable steps on the compressed pairs. Match the expert parameters two epochs later using squared distance divided by the corresponding expert displacement. Optimize the labels and student step size with Adam at 0.001 and 0.000001 respectively. The initial student step size is 0.0005. Teacher interpolation skips the unused student unroll.

Save the unmodified labels and snapshots at updates 5, 10, 15 and 20. A fresh DLinear initialized with seed 8011 trains for 200 steps per candidate with Adam at 0.01. Every ten steps, evaluate validation RRMSE on all original sites. A candidate receives its lowest validation RRMSE. The earliest minimum among all five candidates supplies the sole downstream label tensor. Scoring takes place after the trajectory is complete and uses isolated random state. No test input enters construction.

## Downstream protocol

Randomly permute the prototypes each epoch. Use four groups, each with `round(K / 4)` members except the last group, which receives the remainder. Rescale weights within each group to sum to the nominal group size. Each group contributes one Adam step on weighted squared error in normalized space. FourierGNN accumulates temporal micro-batches of eight before that step.

For the graph models, the same location encoder operates on per-prototype mean histories during fitting and on training-only summaries of original locations for full-domain evaluation. The Fourier model uses its own sequence representation. Validation selects the downstream checkpoint independently of target calibration. The fit entry point reloads the selected checkpoint before its final test pass. Use `--validation-only` to omit that pass.

## Files and checks

| File | Contents |
| --- | --- |
| `view.pt` | Portable CPU tensors for histories, targets and prototype masses |
| `route.npz` | Original anchor indices, origin indices, sparse pooling arrays, masses and temperature |
| `summary.npy` | Original-site history means after training normalization, in site order |
| `metadata.json` | Build configuration, dimensions, training statistics, coverage and stage times |
| `build.json` | Timing, size, memory and device type after successful view reload |
| `experts.pt` | Cold Refined bank, 20 trajectories × 11 checkpoints × 312 parameters |
| `selection.json` | Sampled expert indices, five validation curves and selected round |
| `best_probe.pt` | Selected internal DLinear probe, separate from the downstream `best.pt` |

### Checks performed on the release implementation

The CPU checks used Python 3.10.20, PyTorch 2.10.0, NumPy 2.2.5, SciPy 1.15.3, scikit-learn 1.7.2, threadpoolctl 3.6.0 and pytest 9.0.2. The package metadata allows other compatible versions. For timing comparisons use the same software environment throughout and set the OpenMP and BLAS thread counts to four before starting Python.

- Reconstructed the processed GBA and GLA timelines from all three NPZ splits and checked equality against stored timelines.
- Rebuilt all 15 univariate Direct views using the supplied anchors and checked every element of `x`, `y` and `w` against the reference tensors. Rebuilding GBA seed 0 from newly fitted anchors also matched. All four GBA seed 0 ablation views matched their reference tensors.
- Replayed target updates for the first build of each dataset with its matching expert trajectories and construction inputs. At the recorded selected round, the maximum absolute label discrepancy was below `5e-7`. This checks the label update path conditional on the stored experts and round.
- Compared dense and blocked Direct routing on GBA and CA. Both produced identical routing and view tensors.
- Exercised expert training, five-candidate scoring, random-state isolation, bank reuse, checkpoint loading and the four downstream models on small synthetic CPU inputs.

These are implementation checks. The repository contains no precomputed leaderboard. Confirm end-to-end accuracy and timing with the experiment commands on the intended hardware. Floating-point reductions, library versions, CUDA kernels and fresh clustering can affect exact results.
