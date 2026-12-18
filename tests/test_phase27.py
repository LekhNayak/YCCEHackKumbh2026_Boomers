"""Stage 1 metric, blinding, ablation and checkpoint tests. Use the scoring venv."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytest.importorskip("cell_eval2", reason="run with the Stage 1 scoring environment")
pytest.importorskip("xgboost")
from virtualcell import metrics as M
from virtualcell.phase27.evaluator import (ControlNull, Evaluator, bulk_scores,
                                           native_overlap, ranked)
from virtualcell.phase27.ensemble import (Heterogeneous, ablations, combine, fit_mixture,
                                          restore_prediction, simplex)


def test_overlap_is_not_sign_agreement_and_handles_empty_rows():
    a = np.array([[4, 2, 1], [1, 1, 1], [1, 1, 1]], dtype="f")
    b = np.array([[-4, 1, 3], [1, 1, 1], [1, 1, 1]], dtype="f")
    real = ranked(a, np.array([[1,1,0], [0,0,0], [1,1,1]], bool))
    pred = ranked(b, np.array([[1,1,1], [1,1,1], [0,0,0]], bool))
    np.testing.assert_allclose(native_overlap(["x","y","z"], real, pred), [.5, 0., 0.])
    off = ranked(b, np.ones_like(a, bool), np.array([0,1,2]))
    assert off[0].tolist() == [2, 1]


def test_control_null_matches_existing_bh():
    rng = np.random.default_rng(9923)
    controls = rng.normal(size=(75, 200)).astype("f")
    y = (rng.normal(size=(45, 200))*2).astype("f")
    np.testing.assert_array_equal(ControlNull(controls).mask(y), M.significant_gene_mask(y, controls))


def test_native_bulk_metrics_and_panel_mask():
    rng = np.random.default_rng(534)
    y = rng.normal(size=(15, 125)).astype("f")
    pred = rng.normal(size=y.shape).astype("f")
    keys = np.array([f"T{i}" for i in range(15)])
    genes = np.array([f"C{i}" for i in range(125)])
    col = np.arange(15)
    col[-1] = -1
    for matrix in (pred, np.zeros_like(y), y):
        scores = bulk_scores(keys, genes, col, y, matrix)
        for dist in ("l1", "cosine"):
            expect = M.perturbation_discrimination_score(matrix, y, col, dist)
            np.testing.assert_allclose(scores["pds_"+dist], expect["per_perturbation"])
        assert scores["mae"].mean() == pytest.approx(M.mae(matrix, y))
    pred[:, :14] = 1.e5
    score = bulk_scores(keys, genes, col, y, pred)["pds_cosine"]
    pred[:, :14] = 0
    np.testing.assert_array_equal(score, bulk_scores(keys, genes, col, y, pred)["pds_cosine"])


def test_all_three_families_positive_and_drop_one_removes_component():
    for bad in ([-1,1,2], [0,0,0], [0,np.inf,1]):
        with pytest.raises(ValueError):
            simplex(bad)
    a = np.ones((4, 12), dtype="f")
    parts = dict(mlp=a, kernel=2*a, xgboost=4*a, cols=np.full(4,-1), dip=-.5,
                 tail=a[0], floor=a[0])
    rows = dict(ablations(parts, [1,1,2], "raw"))
    np.testing.assert_allclose(rows["heterogeneous"], 2.75)
    np.testing.assert_allclose(rows["without_xgboost"], 1.5)
    np.testing.assert_allclose(rows["without_mlp"], 10/3)
    np.testing.assert_allclose(rows["without_kernel"], 3.)


def test_oof_blindness_and_checkpoint(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(85, 100)).astype("f")
    ids = np.arange(65)
    cols = np.arange(85)
    names = np.array([f"S{i}" for i in range(85)])
    genes = np.array([f"S{i}" for i in range(100)])
    ctl = rng.normal(scale=.25, size=(30, 100)).astype("f")
    floor = ctl.std(0, ddof=1)
    cfg = json.loads((ROOT/"configs/phase27.json").read_text())
    cfg.update(folds=2, epochs=1, rank=32, blend_grid=[[1,2,3],[2,1,1]])
    cfg["xgb"]["n_estimators"] = 2
    def run(data):
        return fit_mixture(ids, data[ids], cols, names, genes, names, ControlNull(ctl),
                           floor, cfg, lambda **k: None)
    fit = run(x)
    assert min(fit["weights"]) > 0 and sum(fit["weights"]) == pytest.approx(1)
    x[65:] = 9999
    assert fit == run(x)
    model = Heterogeneous(ids, x[ids], cols, names, cfg)
    with pytest.raises(ValueError):
        model.components(ids[:2], floor)
    q = np.arange(65,85)
    data = SimpleNamespace(delta=x, target_col=cols, target_symbol=names,
                           fingerprint="toy", control_delta=ctl)
    checkpoint = tmp_path / "test.pt"
    model.save(checkpoint, "toy", cfg, fit["weights"], "consensus")
    pred = combine(model.components(q, floor), fit["weights"], "consensus")
    np.testing.assert_allclose(restore_prediction(checkpoint, data, q), pred, atol=2.e-5)
    data.fingerprint = "wrong"
    with pytest.raises(ValueError):
        restore_prediction(checkpoint, data, q)



def test_external_de_table_contract():
    import polars as pl
    sys.path.insert(0, str(ROOT / "scripts"))
    from score_stage1_de import score_paired_de
    real = pl.DataFrame({"target": ["a"]*3, "feature": ["x", "y", "z"],
                         "log2_fold_change": [1., 2., 3.], "p_adj": [.01, .02, .3]})
    pred = real.with_columns(pl.Series("p_adj", [.01,.2,.01]))
    assert score_paired_de(real, pred)["mean"] == .5
    with pytest.raises(ValueError):
        score_paired_de(real, pred.head(2))

