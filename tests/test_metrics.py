"""Self-checks for the non-trivial logic: PDS ranking, BH-FDR, split hygiene.

    python tests/test_metrics.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from virtualcell import metrics as M                    # noqa: E402
from virtualcell.splits import check_no_leakage, make_target_splits  # noqa: E402

rng = np.random.default_rng(0)


def test_pds_perfect_and_chance():
    true = rng.normal(size=(60, 200))
    r = M.perturbation_discrimination_score(true.copy(), true)
    assert abs(r["pds"] - 1.0) < 1e-9, f"perfect prediction should score 1.0, got {r['pds']}"

    # An identical prediction for every target cannot discriminate: all distances to a
    # given true profile are equal across predictions, so every rank is the mid-rank.
    const = np.repeat(true.mean(0, keepdims=True), 60, axis=0)
    r = M.perturbation_discrimination_score(const, true)
    assert 0.3 < r["pds"] < 0.7, f"collapsed prediction should be near chance, got {r['pds']}"

    shuffled = true[rng.permutation(60)]
    r = M.perturbation_discrimination_score(shuffled, true)
    assert r["pds"] < 0.7, f"shuffled prediction should not score high, got {r['pds']}"


def test_pds_excludes_target_gene():
    """A prediction that only gets the target's own gene right must score at chance."""
    true = rng.normal(size=(40, 100)) * 0.1
    tcol = rng.integers(0, 100, size=40)
    true[np.arange(40), tcol] = -3.0
    pred = np.zeros_like(true)
    pred[np.arange(40), tcol] = -3.0
    with_excl = M.perturbation_discrimination_score(pred, true, tcol)["pds"]
    without = M.perturbation_discrimination_score(pred, true, None)["pds"]
    assert without > 0.9, f"without exclusion the own-gene trick should win, got {without}"
    assert with_excl < 0.75, f"with exclusion it must not, got {with_excl}"


def test_bh_fdr_mask():
    ctrl = rng.normal(size=(100, 500)) * 0.1
    true = rng.normal(size=(8, 500)) * 0.1
    true[:, :25] += 2.0                                   # 25 obvious hits per target
    mask = M.significant_gene_mask(true, ctrl, fdr=0.05)
    assert mask[:, :25].mean() > 0.9, "planted effects should be called significant"
    assert mask[:, 25:].mean() < 0.05, "null genes should mostly not be called"
    loose = M.significant_gene_mask(true, ctrl, fdr=0.20)
    assert loose.sum() >= mask.sum(), "a looser FDR cannot call fewer genes"


def test_delta_pearson_gating():
    true = rng.normal(size=(5, 300))
    mask = np.zeros((5, 300), bool)
    mask[0, :50] = True                                   # only target 0 is scoreable
    r = M.delta_pearson_degs(true.copy(), true, mask)
    assert r["n_scored"] == 1, f"expected 1 scored target, got {r['n_scored']}"
    assert abs(r["delta_pearson_degs"] - 1.0) < 1e-9


def test_split_hygiene():
    from virtualcell.splits import PHASE1_FRACTIONS
    genes = np.array([f"ENSG{i:05d}" for i in range(500)])
    s = make_target_splits(genes, seed=7, fractions=PHASE1_FRACTIONS)
    check_no_leakage(s)
    assert len(s["train_genes"]) + len(s["val_genes"]) + len(s["test_genes"]) == 500
    again = make_target_splits(genes, seed=7, fractions=PHASE1_FRACTIONS)
    other = make_target_splits(genes, seed=8, fractions=PHASE1_FRACTIONS)
    assert again["val_genes"] == s["val_genes"], "not reproducible"
    assert other["val_genes"] != s["val_genes"], "split_seed ignored"


# ---------------------------------------------------------------- Phase 1.5 regressions

def test_pds_exclusion_conventions():
    """Panel-wide exclusion must score every pair over an identical gene set."""
    true = rng.normal(size=(50, 300)) * 0.1
    tcol = rng.choice(300, size=50, replace=False)
    true[np.arange(50), tcol] = -3.0
    pred = true + rng.normal(size=true.shape) * 0.05

    panel = M.perturbation_discrimination_score(pred, true, tcol, exclusion="panel")
    per_row = M.perturbation_discrimination_score(pred, true, tcol, exclusion="per_row")
    none = M.perturbation_discrimination_score(pred, true, tcol, exclusion="none")

    assert panel["n_genes_scored"] == 300 - 50, "panel-wide must physically drop the columns"
    assert per_row["n_genes_scored"] == 300, "per-row keeps the columns, blanking in place"
    assert none["n_genes_scored"] == 300
    assert panel["exclusion"] == "panel"
    for r in (panel, per_row, none):
        assert 0.0 <= r["pds"] <= 1.0

    try:
        M.perturbation_discrimination_score(pred, true, tcol, exclusion="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown exclusion mode must raise")


def test_panel_exclusion_blocks_the_own_gene_trick():
    """A predictor that only knows the own-gene dip must sit at chance under panel-wide."""
    true = rng.normal(size=(40, 200)) * 0.1
    tcol = rng.choice(200, size=40, replace=False)
    true[np.arange(40), tcol] = -3.0
    pred = np.zeros_like(true)
    pred[np.arange(40), tcol] = -3.0

    assert M.perturbation_discrimination_score(
        pred, true, tcol, exclusion="none")["pds"] > 0.9, "without exclusion it should win"
    assert M.perturbation_discrimination_score(
        pred, true, tcol, exclusion="panel")["pds"] < 0.75, "panel-wide must neutralise it"


def test_split_seed_and_partitions():
    genes = np.array([f"G{i:05d}" for i in range(1000)])
    s = make_target_splits(genes, split_seed=11)
    check_no_leakage(s)
    assert set(s["partitions"]) == {"train", "val", "calib", "dev", "final"}
    assert sum(len(s[f"{p}_genes"]) for p in s["partitions"]) == 1000

    # split_seed alone controls membership; it must be reproducible and seed-sensitive
    assert make_target_splits(genes, split_seed=11)["final_genes"] == s["final_genes"]
    assert make_target_splits(genes, split_seed=12)["final_genes"] != s["final_genes"]

    # duplicate keys are rejected -- this is what the 'nan' Ensembl bug produced
    dupes = np.array(["nan", "nan"] + [f"G{i}" for i in range(98)])
    try:
        make_target_splits(dupes)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate target keys must raise")


def test_active_learning_split_is_disjoint():
    from virtualcell.splits import make_active_learning_split
    genes = np.array([f"G{i:05d}" for i in range(1200)])
    s = make_target_splits(genes, split_seed=5)
    al = make_active_learning_split(s, n_initial=100, split_seed=5)

    init, cand, ev = (set(al[k].tolist()) for k in ("initial_idx", "candidate_idx", "eval_idx"))
    assert not (init & cand), "the initial labelled seed must leave the candidate pool"
    assert not ((init | cand) & ev), "evaluation set must be disjoint from the pool"
    assert len(cand) >= 200, "pool must support 10 rounds of 20 acquisitions"
    final = set(s["final_idx"].tolist())
    assert not ((init | cand | ev) & final), "the reserved final split must never be used"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"{len(fns)} checks passed")
