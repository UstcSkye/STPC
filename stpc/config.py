"""Frozen dataset and forecaster settings. All rates are fractions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    windows: tuple[int, int, int]
    sites: int
    features: int
    first_seed: int
    target: str

    @property
    def seeds(self):
        return range(self.first_seed, self.first_seed + 3)


DATASETS = {
    "GBA": Dataset((1186, 396, 395), 2352, 1, 0, "flow"),
    "GLA": Dataset((1186, 396, 395), 3834, 1, 701, "flow"),
    "CA": Dataset((1186, 396, 395), 8600, 1, 1001, "flow"),
    "ERA5": Dataset((1282, 428, 427), 6561, 6, 901, "10U"),
    "CAMS": Dataset((1534, 511, 511), 7070, 6, 1101, "CO"),
}
SPLITS = ("train", "val", "test")
FIT_SEEDS = (8011, 8012, 8013)
VARIANTS = ("full", "kmeans_mean", "response_hard", "history_soft", "segment_random")
ROUNDS = (0, 5, 10, 15, 20)
SCHEDULES = {
    "mtgnn": {name: (0.01, 400) for name in DATASETS},
    "stgcn": {name: (0.001, 300) for name in DATASETS},
    "gwave": dict(
        zip(DATASETS, [(0.003, 400), (0.01, 300), (0.01, 400), (0.003, 400), (0.01, 400)])
    ),
    "fgnn": dict(
        zip(DATASETS, [(0.003, 500), (0.003, 500), (0.003, 500), (0.003, 100), (0.001, 100)])
    ),
}


def counts(m, n, time_rate=0.10, space_rate=0.05):
    b, k = round(m * time_rate), round(n * space_rate)
    if not 1 <= b <= m or not 2 <= k <= n:
        raise ValueError("Budget must retain at least one window and two locations")
    return b, k
