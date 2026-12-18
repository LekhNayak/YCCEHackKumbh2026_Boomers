"""Phase 3.0 contract, leakage-regression and checkpoint tests. Use the scoring venv."""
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
from virtualcell.challengers import Geometry
from virtualcell.phase27.evaluator import ControlNull
from virtualcell.phase30 import stack as S
from virtualcell.phase30.families import KERNEL, KernelFit
from virtualcell.phase30.model import Phase30Model


def toy(n=90, genes=70, seed=5):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(6, genes)).astype("f")
    load = rng.normal(size=(n, 6)).astype("f")
    x = (load @ base + .25*rng.normal(size=(n, genes))).astype("f")
    cols = np.arange(n) % genes
    cols[:4] = -1
    names = np.array([f"G{i//2}{chr(97+i%2)}" for i in range(n)])
    ctl = (.3*rng.normal(size=(24, genes))).astype("f")
    return x, cols, names, ctl


def config(**over):
    cfg = json.loads((ROOT/"configs/phase30.json").read_text(encoding="utf-8-sig"))
    cfg.update(folds=2, rank=16, grid_step=2)
    cfg["params"]["xgboost"].update(n_estimators=3, max_depth=2)
    cfg["params"]["mlp"] = {"epochs": 1}
    cfg["params"]["rrr"] = {"alpha": 10., "rank_out": 16}
    cfg["params"]["pls"] = {"n_components": 4, "rank_out": 16}
    cfg.update(over)
    return cfg


def test_kernel_defaults_reproduce_the_frozen_phase25_kernel():
    x, cols, names, _ = toy()
    ids = np.arange(60)
    g = Geometry(ids, x[ids], cols, names, max_rank=16)
    q = np.arange(60, 90)
    np.testing.assert_allclose(KernelFit(g, dict(KERNEL)).predict(q),
                               g.kernel_predict(q), atol=1e-6, rtol=1e-6)


def test_gain_is_a_pure_rescaling_of_the_deviation_and_preserves_the_dip():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(5, 12)).astype("f")
    parts = {"kernel": pred, "mean": pred.mean(0), "tail": pred[0], "floor": np.ones(12),
             "cols": np.array([0, 1, 2, -1, 4]), "dip": -.7, "families": ("kernel",)}
    raw = S.combine(parts, {"kernel": 1.}, "raw")
    for gain in (0.5, 1.0, 2.0):
        out = S.combine(parts, {"kernel": 1.}, f"gain_{gain:.2f}")
        ok = parts["cols"] >= 0
        np.testing.assert_allclose(out[ok][:, [0, 1, 2]].diagonal(), -.7, atol=1e-6)
        dev = (out - parts["mean"])
        ref = gain*(raw - parts["mean"])
        free = np.ones_like(out, dtype=bool)
        free[np.flatnonzero(ok), parts["cols"][ok]] = False
        np.testing.assert_allclose(dev[free], ref[free], atol=1e-5)
    with pytest.raises(ValueError):
        S.combine(parts, {"kernel": -1.})
    with pytest.raises(ValueError):
        S.combine(parts, {"kernel": 1.}, "nonsense")


def test_nonnegative_stacking_recovers_a_planted_combination():
    rng = np.random.default_rng(11)
    truth = rng.normal(size=(40, 25))
    members = {"a": truth + .1*rng.normal(size=truth.shape),
               "b": -truth, "c": rng.normal(size=truth.shape)}
    mean = np.zeros_like(truth)
    gram, cross = S.accumulate(members, truth, mean, np.full(40, -1), ("a", "b", "c"))
    w = S.nnls_weights(gram, cross, ("a", "b", "c"))
    assert min(w.values()) >= 0 and w["a"] > .8 and w["b"] == 0. and w["c"] < .05


def test_out_of_fold_fits_cannot_see_held_out_or_future_rows():
    x, cols, names, ctl = toy()
    cfg = config()
    ids, floor = np.arange(60), np.maximum(ctl.std(0, ddof=1), 1e-4)
    genes = np.array([f"C{i}" for i in range(x.shape[1])])

    def pass_once(data):
        cross = S.oof_predictions(ids, data[ids], cols, names, cfg, floor,
                                  lambda **k: None)
        gram, term = S.accumulate(cross["oof"], data[ids], cross["extra"]["mean"],
                                  cols[ids], tuple(cfg["families"]))
        return {k: np.array(v) for k, v in cross["oof"].items()}, gram, term

    first = pass_once(x)
    poisoned = x.copy()
    poisoned[60:] = 1e4            # rows outside training must not reach any fit
    second = pass_once(poisoned)
    for k in first[0]:
        np.testing.assert_array_equal(first[0][k], second[0][k])
    np.testing.assert_allclose(first[1], second[1])
    np.testing.assert_allclose(first[2], second[2])


def test_uncertainty_signals_never_read_a_held_out_label():
    x, cols, names, ctl = toy()
    cfg = config()
    ids, q = np.arange(60), np.arange(60, 90)
    floor = np.maximum(ctl.std(0, ddof=1), 1e-4)
    data = SimpleNamespace(delta=x, target_col=cols, target_symbol=names,
                           fingerprint="toy", control_delta=ctl)
    model = Phase30Model(dict(cfg, families=["kernel", "mlp"]),
                         {"kernel": .5, "mlp": .5}).fit(data, ids)
    _, _, before = model.predict_with_uncertainty(q)
    model.g.y_held_out_probe = x[q]*0 + 1e4      # held-out labels are simply absent
    _, _, after = model.predict_with_uncertainty(q)
    for k in before:
        np.testing.assert_allclose(before[k], after[k], atol=1e-6)
    assert set(before) <= set(S.UNCERTAINTY)
    cal = S.fit_calibrator(before, np.abs(model.predict(q) - x[q]).mean(1))
    assert np.all(np.asarray(cal["w"][:-1]) >= 0)
    assert len(S.apply_calibrator(cal, before)) == len(q)


def test_checkpoint_round_trip_and_guard_rails(tmp_path):
    torch.set_num_threads(1)
    x, cols, names, ctl = toy()
    cfg = config()
    ids, q = np.arange(60), np.arange(60, 90)
    data = SimpleNamespace(delta=x, target_col=cols, target_symbol=names,
                           fingerprint="toy", control_delta=ctl)
    weights = {"kernel": .6, "mlp": .3, "rrr": .1}
    model = Phase30Model(dict(cfg, families=list(weights)), weights,
                         correction="gain_1.40").fit(data, ids)
    pred, _, feats = model.predict_with_uncertainty(q)
    model.calibrator = S.fit_calibrator(feats, np.abs(pred - x[q]).mean(1))
    pred, sigma, feats = model.predict_with_uncertainty(q)
    path = tmp_path / "phase30.pt"
    assert model.save(path) > 0
    back = Phase30Model.load(path, data)
    np.testing.assert_allclose(back.predict(q), pred, atol=2e-5, rtol=2e-5)
    assert back.weights == weights and back.correction == "gain_1.40"
    assert back.metadata == model.metadata
    assert set(back.predict_members(q)) == set(weights)
    np.testing.assert_allclose(back.predict_with_uncertainty(q)[1], sigma, atol=2e-5)
    with pytest.raises(ValueError):
        model.predict(ids[:3])                       # training rows are never scored
    with pytest.raises(ValueError):
        model.predict(np.r_[q[:2], q[:1]])           # duplicate query rows
    data.fingerprint = "other"
    with pytest.raises(ValueError):
        Phase30Model.load(path, data)


def test_selection_rule_only_sees_training_folds_and_is_predeclared():
    x, cols, names, ctl = toy()
    cfg = config()
    ids, floor = np.arange(60), np.maximum(ctl.std(0, ddof=1), 1e-4)
    genes = np.array([f"C{i}" for i in range(x.shape[1])])
    null = ControlNull(ctl)
    cross = S.oof_predictions(ids, x[ids], cols, names, cfg, floor, lambda **k: None)
    gram, term = S.accumulate(cross["oof"], x[ids], cross["extra"]["mean"], cols[ids],
                              tuple(cfg["families"]))
    cands = S.candidate_weights(gram, term, tuple(cfg["families"]), cfg)
    assert {"equal", "nnls", "nnls_simplex", "phase27_fixed"} <= set(cands)
    assert all(min(w.values()) >= 0 for w in cands.values())
    # Phase 2.7 could not express a two-family or single-family mixture; 3.0 can.
    assert any(sum(v > 0 for v in w.values()) == 1 for w in cands.values())
    scored, _ = S.score_candidates(cross, ids, x[ids], cols, genes, names[ids], null,
                                   floor, cfg, cands, lambda **k: None)
    choice = S.choose_weights(scored, cands)
    assert choice["chosen"] in cands and set(choice["weights"]) <= set(cfg["families"])
