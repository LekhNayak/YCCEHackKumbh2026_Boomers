"""Target-gene-level splits.

The task is generalization to *unseen perturbation targets*, so the split unit is the
target gene, never the row. data.load_perturbation_data already collapses P1/P2/P1P2
replicates into one row per gene, which makes a replicate straddling the split impossible
by construction rather than by convention.

Two seeds, kept deliberately separate (Phase 1.5 item 3):

* ``split_seed``  decides which genes land in which partition.
* ``model_seed``  decides weight initialisation and batch order.

Phase 1 conflated them behind one ``--seed``, so a "seed sweep" varied both at once and
could not say whether the spread came from the split or the initialisation. They are now
independent arguments everywhere.

Partitions (Phase 1.5 item 5). ``final`` is reserved and untouched: it is scored once, at
the end of all development, and no selection decision may read it.

    train  45%   model fitting
    val    15%   model selection, early stopping, blend weights, calibration of alpha
    calib  10%   uncertainty calibration only (Phase 2 item 8)
    dev    15%   development comparisons -- the Phase 1 "test" split
    final  15%   RESERVED, scored once
"""

from __future__ import annotations

import json

import numpy as np

DEFAULT_FRACTIONS = {"train": 0.45, "val": 0.15, "calib": 0.10, "dev": 0.15, "final": 0.15}

# Phase 1's 70/15/15. Kept so Phase 1 results stay exactly reproducible.
PHASE1_FRACTIONS = {"train": 0.70, "val": 0.15, "dev": 0.15}


def make_target_splits(target_key: np.ndarray, split_seed: int = 20261218,
                       fractions: dict[str, float] | None = None,
                       seed: int | None = None) -> dict:
    """Disjoint target-gene partitions, reproducible from `split_seed`.

    `fractions` defaults to the five-way Phase 1.5 layout. Pass `PHASE1_FRACTIONS`
    explicitly to reproduce the Phase 1 three-way split -- the scheme is never inferred,
    so a caller can never get a different partitioning than it asked for.
    `seed` is an accepted alias for `split_seed`.
    """
    if seed is not None:
        split_seed = seed
    if fractions is None:
        fractions = DEFAULT_FRACTIONS
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1.0, got {sum(fractions.values())}")
    if len(set(target_key)) != len(target_key):
        raise ValueError("target_key contains duplicates; use PerturbationData.target_key")

    n = len(target_key)
    perm = np.random.default_rng(split_seed).permutation(n)

    out: dict = {"split_seed": split_seed, "n_targets": n, "fractions": dict(fractions),
                 "partitions": list(fractions)}
    start = 0
    for name, frac in fractions.items():
        stop = start + int(round(frac * n))
        if name == list(fractions)[-1]:
            stop = n                       # last partition absorbs the rounding remainder
        idx = np.sort(perm[start:stop])
        out[f"{name}_idx"] = idx
        out[f"{name}_genes"] = target_key[idx].tolist()
        start = stop

    # Phase 1 aliases, so existing callers keep working.
    if "dev" in fractions:
        out["test_idx"], out["test_genes"] = out["dev_idx"], out["dev_genes"]
    check_no_leakage(out)
    return out


def save_splits(splits: dict, path: str) -> None:
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in splits.items()}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)


def check_no_leakage(splits: dict) -> None:
    """Every pair of partitions must be disjoint, and the union must cover each gene once."""
    parts = splits.get("partitions") or ["train", "val", "test"]
    sets = {p: set(splits[f"{p}_genes"]) for p in parts if f"{p}_genes" in splits}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sets[a] & sets[b]
            if shared:
                raise AssertionError(
                    f"{a}/{b} share {len(shared)} target genes, e.g. {sorted(shared)[:3]}")
    total = sum(len(v) for v in sets.values())
    if "n_targets" in splits and total != splits["n_targets"]:
        raise AssertionError(
            f"partitions cover {total} genes but there are {splits['n_targets']}")


def make_active_learning_split(splits: dict, pool_from=("train",),
                               eval_from=("dev",), n_initial: int = 300,
                               split_seed: int = 20261218) -> dict:
    """Retrospective replay. Reserve val for selection, calib for uncertainty,
    dev for the fixed curve and final for a separate future evaluation.
    """
    if tuple(pool_from) != ("train",) or tuple(eval_from) != ("dev",):
        raise ValueError("The pool must use only train and the evaluation set only dev")
    check_no_leakage(splits)
    parts = ("train", "val", "calib", "dev", "final")
    rows = {}
    for key in parts:
        a = np.asarray(splits[f"{key}_idx"])
        if a.ndim != 1 or a.dtype.kind not in "iu" or not len(a):
            raise ValueError(f"Missing or invalid {key} partition")
        if len(a) != len(set(splits[f"{key}_genes"])):
            raise ValueError(f"Duplicate or missing {key} keys")
        rows[key] = a
    merged = np.concatenate(list(rows.values()))
    if not np.array_equal(np.sort(merged), np.arange(splits["n_targets"])):
        raise ValueError("Partitions must cover each row once without overlaps")
    if not 0 < n_initial < len(rows["train"]):
        raise ValueError("Initial labels must leave a non-empty candidate pool")
    shuffled = np.random.default_rng(split_seed + 977).permutation(rows["train"])
    initial, candidates = np.sort(shuffled[:n_initial]), np.sort(shuffled[n_initial:])
    return {"initial_idx": initial, "candidate_idx": candidates,
            "eval_idx": np.sort(rows["dev"]), "split_seed": split_seed,
            "n_initial": int(len(initial)), "n_candidates": int(len(candidates)),
            "n_eval": int(len(rows["dev"]))}


def training_view(delta, initial_idx, val_idx):
    """Give training only the seed labels and separate checkpoint validation rows.
    Newly revealed labels must be inserted explicitly using the oracle response.
    """
    view = np.full_like(delta, np.nan, dtype=np.float32)
    view[initial_idx] = delta[initial_idx]
    view[val_idx] = delta[val_idx]
    return view
