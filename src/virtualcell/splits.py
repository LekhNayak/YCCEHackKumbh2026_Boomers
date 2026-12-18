"""Target-gene-level splits.

The task is generalization to *unseen perturbation targets*, so the split unit is the
target gene, never the row.  data.load_perturbation_data already collapses P1/P2/P1P2
replicates into one row per gene, which makes a replicate straddling the split
impossible by construction rather than by convention.
"""

from __future__ import annotations

import json

import numpy as np


def make_target_splits(target_ensg: np.ndarray, seed: int = 20261218,
                       val_frac: float = 0.15, test_frac: float = 0.15) -> dict:
    """Disjoint train / val / test target-gene index sets, reproducible from `seed`."""
    n = len(target_ensg)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val, n_test = int(round(val_frac * n)), int(round(test_frac * n))
    test_idx = np.sort(perm[:n_test])
    val_idx = np.sort(perm[n_test:n_test + n_val])
    train_idx = np.sort(perm[n_test + n_val:])
    assert not (set(train_idx) & set(val_idx) & set(test_idx))
    return {
        "seed": seed, "n_targets": n,
        "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx,
        "train_genes": target_ensg[train_idx].tolist(),
        "val_genes": target_ensg[val_idx].tolist(),
        "test_genes": target_ensg[test_idx].tolist(),
    }


def save_splits(splits: dict, path: str) -> None:
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in splits.items()}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)


def check_no_leakage(splits: dict) -> None:
    tr, va, te = (set(splits[k]) for k in ("train_genes", "val_genes", "test_genes"))
    for a, b, name in ((tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")):
        if a & b:
            raise AssertionError(f"{name} share {len(a & b)} target genes")
