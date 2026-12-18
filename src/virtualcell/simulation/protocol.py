"""A seeded replay inside the development data. The original final rows stay locked."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json

import numpy as np

from ..services.datasets import ROOT, list_datasets
from ..splits import make_active_learning_split, make_target_splits

CANONICAL = 20261218
POLICIES = ("random", "uncertainty", "diversity", "combined", "coverage",
            "variance_reduction", "hybrid", "calibrated_combined", "calibrated_hybrid")
MODELS = ("phase26", "phase30", "vcnext")
ENSEMBLES = ("dynamic", "stage1_ratio", "dataset_average", "conservative", "capped", "kernel_only")


def mlp_grid(ensemble, dataset):
    """Candidate weights in tie-break order. Kernel weight is the complement."""
    if dataset not in list_datasets() or ensemble not in ENSEMBLES:
        raise ValueError("Unknown dataset or ensemble")
    return {
        "dynamic": (0., .25, .5, .75, 1.),
        "stage1_ratio": (.25,),
        "dataset_average": (.45,) if dataset == "K562" else (0.,),
        "conservative": (.25,) if dataset == "K562" else (.10,),
        "capped": (0., .25, .5),
        "kernel_only": (0.,),
    }[ensemble]


@dataclass(frozen=True)
class SimulationConfig:
    dataset: str = "K562"
    model: str = "phase30"
    # `hybrid`, not `calibrated_hybrid`: in the recorded five-seed runs the calibrated
    # variant LOSES to Uniform Random on both lines (-0.01162 K562, -0.00851 RPE1) while
    # `hybrid` wins 11 of 12. Failing to beat Random is a Stage 2 disqualifier, so the
    # default must not be the arm that loses. See docs/SUBMISSION_MODEL_CHOICE.md.
    policy: str = "hybrid"
    split_seed: int = CANONICAL
    start_seed: int = CANONICAL
    # Five seeds, because the handbook's mandatory baseline is "Uniform Random Acquisition
    # (20 genes/round averaged across 5 seeds)". One seed makes the comparison a coin flip:
    # a single K562 random arm spans 0.5996 to 0.6090 ALC-AUC, three times the gain measured.
    random_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    initial: int = 300
    batch: int = 20
    rounds: int = 10
    split_mode: str = "random"
    ensemble: str = "dynamic"

    def __post_init__(self):
        if self.split_mode not in ("random", "grouped"):
            raise ValueError("split_mode must be random or grouped")
        if self.dataset not in list_datasets() or self.model not in MODELS:
            raise ValueError("Unknown dataset or live model")
        if self.ensemble not in ENSEMBLES or (self.model != "phase30" and self.ensemble != "dynamic"):
            # Only Phase 3.0 mixes two families, so only it has ensemble weights to choose.
            raise ValueError("Ensemble weights are a Phase 3.0 option; other models take the "
                             "'dynamic' default")
        if self.policy not in POLICIES:
            raise ValueError(f"Expected a policy in {POLICIES}")
        if not isinstance(self.random_seeds, (tuple, list)) or not self.random_seeds:
            raise ValueError("Specify at least one random seed")
        object.__setattr__(self, "random_seeds", tuple(self.random_seeds))
        for x in (self.split_seed, self.start_seed, *self.random_seeds):
            if type(x) is not int or not 0 <= x < 2**32:
                raise ValueError("Seeds must be unsigned 32-bit integers")
        if len(set(self.random_seeds)) != len(self.random_seeds):
            raise ValueError("Random seeds must be distinct")
        if (self.initial, self.batch, self.rounds) != (300, 20, 10) or any(
                type(v) is not int for v in (self.initial, self.batch, self.rounds)):
            raise ValueError("The benchmark requires 300 initial labels and 10 x 20 queries")

    @classmethod
    def from_file(cls, path=ROOT / "configs/simulation.json", **overrides):
        return cls(**(json.loads(path.read_text(encoding="utf-8-sig")) | overrides))

    def as_dict(self):
        return dict(asdict(self), random_seeds=list(self.random_seeds))


def partitions(keys, cfg, names=None):
    base = make_target_splits(keys, split_seed=CANONICAL)
    if cfg.split_mode == "grouped" or cfg.split_seed != CANONICAL:
        del base["test_idx"], base["test_genes"]
        # Only reshuffle train and dev. Re-seeding the entire archive could
        # put original final rows in the live demonstration.
        n = len(base["train_idx"])
        eligible = np.sort(np.r_[base["train_idx"], base["dev_idx"]])
        if cfg.split_mode == "grouped":
            from ..challengers import grouped_holdout
            if names is None or len(names) != len(keys):
                raise ValueError("Grouped holdout needs aligned target symbols")
            train, dev = grouped_holdout(eligible, names, cfg.split_seed)
            if len(train) < cfg.initial + cfg.batch * cfg.rounds:
                raise ValueError("Grouped split cannot support the acquisition budget")
        else:
            order = np.random.default_rng(cfg.split_seed).permutation(eligible)
            train, dev = order[:n], order[n:]
        for name, rows in (("train", train), ("dev", dev)):
            base[name + "_idx"] = np.sort(rows)
            base[name + "_genes"] = keys[np.sort(rows)].tolist()
    return make_active_learning_split(base, n_initial=cfg.initial, split_seed=cfg.start_seed)
