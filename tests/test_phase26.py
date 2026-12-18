"""Leakage, numerical, model selection and replay checks for Phase 2.6."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from virtualcell.challengers import Geometry, Predictor
from virtualcell.oracle import VirtualOracle
from virtualcell.replay25 import Panel, save
from virtualcell.validation25 import fit_plan
from virtualcell.phase26.fidelity import choose, select_initial, variants, VARIANTS, measure
from virtualcell.phase26.policies import (conditional_covariance, other_gain, greedy_variance,
                                           greedy_coverage, propose)
from virtualcell.phase26.replay import evaluate, run_policy, areas


def config():
    cfg = json.loads((ROOT / "configs/phase26.json").read_text(encoding="utf-8-sig"))
    cfg.update(initial=40, folds=2, epochs=[1], batch=5, rounds=2)
    return cfg


def test_variance_gain_excludes_own_prediction_and_updates_conditionally():
    k = np.array([[100., 0., 0.], [0., 1., .8], [0., .8, 2.]])
    gain = other_gain(k, np.ones(3, bool), .5)
    np.testing.assert_allclose(gain, [0., .64/1.5, .64/2.5])
    assert greedy_variance(k, 1, .5)[0].tolist() == [1]
    x = np.random.default_rng(0).normal(size=(20, 8))
    gram = x @ x.T
    cov = conditional_covariance(gram, 5, .5)
    picks, gains = greedy_variance(cov, 4, .5)
    observed = list(range(5))
    pool = list(range(5, 20))
    for pick, marginal in zip(picks, gains):
        others = [i for i in pool if i != pick+5]

        def trace(rows):
            cross = gram[np.ix_(others, rows)]
            inverse = np.linalg.inv(gram[np.ix_(rows, rows)] + .5*np.eye(len(rows)))
            return np.trace(gram[np.ix_(others, others)] - cross @ inverse @ cross.T)

        assert marginal == pytest.approx(trace(observed)-trace(observed+[pick+5]))
        pool.remove(pick+5)
        observed.append(pick+5)


def test_coverage_prefers_shared_support_and_survives_ties():
    links = np.eye(6)
    links[3, 4:] = links[4:, 3] = .8
    result, gains = greedy_coverage(links, 2, 4)
    assert result[0] == 1 and gains[0] == pytest.approx(1.6)
    assert len(set(result)) == 4


def test_selection_requires_both_fidelities_and_accuracy_limits():
    cfg = config()
    ref = dict(n_scored=50, des_surrogate=.75, delta_pearson_degs=.4, mae=.1, pds=.62)
    table = {k: ref.copy() for k in VARIANTS}
    table.update(mean=dict(ref, pds=.5, mae=.11), ridge=dict(ref, pds=.55, mae=.11))
    table["tail"].update(des_surrogate=.9, pds=.61)
    table["matched"].update(delta_pearson_degs=.5, mae=.105)
    table["blend"].update(des_surrogate=.78, delta_pearson_degs=.39)
    assert choose(table, cfg)["fallback"]
    table["consensus"].update(des_surrogate=.76, delta_pearson_degs=.41)
    assert choose(table, cfg)["variant"] == "consensus"


def test_ineligible_fidelity_is_missing_not_zero():
    x = np.ones((8, 13), np.float32)
    panel = Panel(np.arange(8), x, np.arange(8), np.zeros_like(x, bool))
    result = measure(x, panel)
    assert result["n_scored"] == 0 and result["des_surrogate"] is None
    curve = [{"selected": dict(result, pds=v)} for v in (.9, .1, .5, .3)]
    row = areas(curve)["selected"]
    assert row["pds"] == pytest.approx(.35) and row["delta_pearson_degs"] is None


def test_no_hidden_labels_in_batch_choices_and_resumption(tmp_path):
    torch.set_num_threads(1)
    cfg = config()
    rng = np.random.default_rng(22)
    y = rng.normal(size=(120, 140)).astype(np.float32)
    controls = rng.normal(scale=.1, size=(50, 140)).astype(np.float32)
    floor = controls.std(0, ddof=1)
    names = np.array([f"X{i//3:02d}A{i}" for i in range(120)])
    cols = np.arange(120)
    cols[::9] = -1
    ids, pool, dev = np.arange(40), np.arange(40, 90), np.arange(90, 110)
    poisoned = y.copy()
    poisoned[40:] = 1.e5
    results = []
    for data in (y, poisoned):
        plan = fit_plan(ids, data[ids], cols, names, floor, cfg)
        choice = select_initial(ids, data[ids], cols, names, floor, controls, cfg, plan)
        model = Predictor(Geometry(ids, data[ids], cols, names), cfg["model_seeds"], plan.epochs)
        picks = {}
        for policy in cfg["policies"]:
            selected, note = propose(policy, pool, model, plan, floor, cfg, 3, 1)
            assert len(set(selected)) == cfg["batch"] and set(selected) <= set(pool)
            picks[policy] = (selected.tolist(), note)
        assert picks["hybrid"][1]["random_slots"] == 1
        predictions = dict(variants(model, dev, plan.recipe, floor))
        assert set(predictions) == set(VARIANTS)
        results.append((choice, picks, predictions))
    assert results[0][:2] == results[1][:2]
    for k in VARIANTS:
        np.testing.assert_array_equal(results[0][2][k], results[1][2][k])
    with pytest.raises(ValueError):
        propose("hybrid", np.r_[ids[:1], pool], model, plan, floor, cfg, 3, 1)

    panel = Panel(dev, y[dev], cols[dev], np.ones_like(y[dev], bool))
    first = evaluate(model, plan, "consensus", floor, panel)
    path = tmp_path / "hybrid.json"

    def simulate():
        return run_policy(VirtualOracle(y, pool, cfg["batch"], cfg["rounds"]),
                          model, plan, "consensus", floor, cfg, panel, first, "hybrid",
                          3, path, "toy", lambda **kw: None)

    record = simulate()
    assert record["audit"]["labels_revealed"] == 10
    partial = {k: record[k] for k in ("policy", "seed", "variant")}
    partial.update(curve=record["curve"][:2], batches=record["batches"][:1],
                   diagnostics=record["diagnostics"][:1])
    save(path, partial)
    assert record == simulate() == simulate()

