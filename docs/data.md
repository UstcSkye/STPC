# Benchmark data

Use the processed windows linked in the [STemDist benchmark data table](https://github.com/kbrother/STemDist/tree/c2e96ea60996e7c1081b9b06e470d17c76b883b2#real-world-datasets-which-we-used). For each row below, choose the processed data link in that table. The original sensor and reanalysis sources require additional preprocessing to match these splits.

| Dataset directory | Sites | Features in source | Channel zero | Train / validation / test windows | Default B × K | Build seeds |
| --- | ---: | ---: | --- | --- | --- | --- |
| GBA | 2,352 | 1 | Traffic flow | 1,186 / 396 / 395 | 119 × 118 | 0, 1, 2 |
| GLA | 3,834 | 1 | Traffic flow | 1,186 / 396 / 395 | 119 × 192 | 701, 702, 703 |
| CA | 8,600 | 1 | Traffic flow | 1,186 / 396 / 395 | 119 × 430 | 1001, 1002, 1003 |
| ERA5 | 6,561 | 6 | 10U, eastward wind at 10 m | 1,282 / 428 / 427 | 128 × 328 | 901, 902, 903 |
| CAMS | 7,070 | 6 | CO, carbon monoxide | 1,534 / 511 / 511 | 153 × 354 | 1101, 1102, 1103 |

## Input layout

Supply each dataset as a folder or a ZIP file named after its dataset code. A ZIP must contain exactly one copy each of `train.npz`, `val.npz` and `test.npz`. A folder takes precedence for files present there.

```text
data/raw/
  GBA/
    train.npz
    val.npz
    test.npz
  GLA.zip
  CA.zip
  ERA5.zip
  CAMS.zip
```

Each NPZ contains floating-point `x` and `y` arrays in the original site and feature order, each with shape `[M, 12, N, F]`. Retain all six source features for both weather datasets, even for a univariate run. The view builder selects the requested channels after preparation.

```bash
python -m stpc prepare --dataset all --raw data/raw --data data/ready
```

The same preparation script can process one split collection at a time.

```bash
python -m stpc prepare --dataset GBA
python -m stpc prepare --dataset GLA
python -m stpc prepare --dataset CA
python -m stpc prepare --dataset ERA5
python -m stpc prepare --dataset CAMS
```

## Split and scaling rules

The chronological benchmark split is fixed. For each split independently, the script concatenates the first timestamp of each history, the remaining eleven steps of the last history and the last twelve future observations. It replays every offset of every history and future to check the reconstruction. The resulting `train.npy`, `val.npy` and `test.npy` files have shape `[M + 23, N, F]`. `dataset.json` records the schema. Check the filenames and original split version if an overlap fails.

Only training histories determine per-channel means and standard deviations. Repeated observations count once per history containing them. The model uses twelve past steps to predict twelve future values of channel zero. The evaluation mask follows the benchmark convention and excludes zero-valued targets. Routing statistics apply their own eligibility mask, detailed in [the method notes](method.md).

The source arrays can be several gigabytes when decompressed. Preparation processes one split at a time. Use `--raw` and `--data` for alternative input and prepared-data roots. Keep each experiment output tree tied to the same data snapshot and site order. The included index lists are specific to these processed files.
