"""Leakage and reproducibility regressions, including hidden-label poisoning."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualcell import acquisition as A
from virtualcell.challengers import Geometry, Predictor, grouped_holdout, symbol_keys
from virtualcell.oracle import VirtualOracle, OracleViolation
from virtualcell.replay25 import Panel, replay, acquire, save
from virtualcell.splits import make_target_splits, make_active_learning_split, training_view
from virtualcell.validation25 import fit_plan, choose


def partitions():
    return make_target_splits(np.array([f"t{i}" for i in range(200)]))


def test_pool_is_train_only_and_dev_cannot_move_with_the_start():
    split = partitions()
    a, b = [make_active_learning_split(split, n_initial=40, split_seed=k) for k in (0, 1)]
    for rows in (a, b):
        np.testing.assert_array_equal(np.sort(np.r_[rows["initial_idx"], rows["candidate_idx"]]),
                                      split["train_idx"])
        np.testing.assert_array_equal(rows["eval_idx"], split["dev_idx"])
    assert not np.array_equal(a["initial_idx"], b["initial_idx"])
    with pytest.raises(ValueError):
        make_active_learning_split(split, n_initial=40, pool_from=("train", "val"))
    with pytest.raises(ValueError):
        make_active_learning_split(split, n_initial=40, eval_from=("calib",))
    split["dev_idx"][0] = split["train_idx"][0]
    with pytest.raises(ValueError):
        make_active_learning_split(split, n_initial=40)


def test_training_view_does_not_alias_labels():
    s = partitions()
    al = make_active_learning_split(s, n_initial=40)
    y = np.ones((200, 6), np.float32)
    visible = training_view(y, al["initial_idx"], s["val_idx"])
    for rows in (al["candidate_idx"], s["dev_idx"], s["calib_idx"], s["final_idx"]):
        assert np.isnan(visible[rows]).all()
    visible[al["initial_idx"]] = 0
    assert y.min() == 1


def test_legacy_poisoned_inputs_rejected():
    y = np.ones((6, 2))
    with pytest.raises(OracleViolation):
        VirtualOracle(y, np.array([1, 1, 3]), 2, 1)
    oracle = VirtualOracle(y, np.arange(6), 2, 1)
    with pytest.raises(OracleViolation):
        oracle.query([0.5, 1.2])
    assert oracle.labels_used == 0


def test_auc_starts_after_first_query():
    assert A.replay_auc([-100., .4, .8, .4]) == pytest.approx(.6)
    with pytest.raises(ValueError):
        A.replay_auc([.1])


def test_mae_guard_and_no_false_pass():
    table = {"mean": {"pds": .5, "mae": .11}, "ridge": {"pds": .54, "mae": .12},
             "a": {"pds": .60, "mae": .1}, "b": {"pds": .65, "mae": .13}}
    assert choose(table)[0] == "a"
    table["a"]["mae"] = .16
    k, gate = choose(table)
    assert k == "b" and not gate["passed_mae"]


def test_name_groups_disjoint_including_transitive_links():
    names = np.array(["AB1", "AB2", "AB11", "CC3", "DD4", "EE5", "FF6"])
    a, b = grouped_holdout(np.arange(len(names)), names, 7)
    for keys in symbol_keys(names):
        assert set(keys[a]).isdisjoint(keys[b])


def test_masked_and_revealed_rows_control_every_selection(tmp_path):
    """Changing hidden labels must leave all scores used for acquisition invariant."""
    torch.set_num_threads(1)
    s = partitions()
    al = make_active_learning_split(s, n_initial=40)
    ids, pool, dev = (al[k] for k in ("initial_idx", "candidate_idx", "eval_idx"))
    rng = np.random.default_rng(91)
    y = rng.standard_normal((200, 247), dtype=np.float32)
    poisoned = y.copy()
    poisoned[np.setdiff1d(np.arange(len(y)), ids)] = 1.e5
    names = np.array([f"{i:03d}A" for i in range(len(y))])
    cols = np.arange(len(y))
    cols[::10] = -1
    cfg = dict(folds=2, fold_seed=5, initial=40, epochs=[1], model_seeds=[41, 42, 43],
               rounds=3, batch=4)
    floor = np.ones(y.shape[1], dtype=np.float32)
    outputs = []
    for values in (y, poisoned):
        plan = fit_plan(ids, values[ids], cols, names, floor, cfg)
        model = Predictor(Geometry(ids, values[ids], cols, names), cfg["model_seeds"], 1)
        p = model.predict(pool, plan.recipe, floor)
        picks = [acquire(k, np.random.default_rng(44), pool, model, plan, floor, 4)
                 for k in ("random", "combined", "calibrated", "diversity",
                           "calibrated_combined", "uncertainty")]
        outputs.append((plan.report, p.pred, p.risk, plan.expected_mae(p.risk), picks))
    assert outputs[0][0] == outputs[1][0]
    for a, b in zip(outputs[0][1:], outputs[1][1:]):
        np.testing.assert_array_equal(a, b)

    # A resumed simulation must replay the same labels and reproduce subsequent picks.
    def simulate():
        return replay(VirtualOracle(y, pool, cfg["batch"], cfg["rounds"]), plan,
                      model, first, panel, floor, cfg, "random", 8, tmp_path, "toy",
                      lambda **kw: None)
    panel = Panel(dev, y[dev], cols[dev], np.ones_like(y[dev], dtype=bool))
    first = panel.evaluate(model, plan, floor, detail=True)
    a = simulate()
    initial = {"policy": "random", "seed": 8, "batches": a["batches"][:1],
               "curve": a["curve"][:2]}
    save(tmp_path / "random_8.json", initial)
    b = simulate()
    assert a == b
    assert b["audit"]["labels_revealed"] == 12
    assert b["audit"]["all_within_pool"] and b["audit"]["no_duplicate_labels"]

