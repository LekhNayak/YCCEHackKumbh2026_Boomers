"""Small deterministic offline experiments that exercise the real policies and oracle."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from virtualcell.services import simulation_service as api
from virtualcell.simulation.engine import Engine
from virtualcell.simulation.protocol import POLICIES, SimulationConfig, partitions
from virtualcell.splits import make_target_splits


def fake(line="K562"):
    rng = np.random.default_rng(55)
    n, width = 1140, 52
    return SimpleNamespace(cell_line=line, fingerprint=line, target_key=np.arange(n),
        target_col=np.arange(n) % 25, target_symbol=np.array([f"T{i:04}" for i in range(n)]),
        delta=rng.standard_normal((n, width)).astype("f"),
        control_delta=rng.normal(0, .2, (18, width)).astype("f"))


@pytest.fixture
def root(tmp_path):
    configs = tmp_path/"configs"
    configs.mkdir()
    cfg = json.loads((ROOT/"configs/phase26.json").read_text())
    cfg.update(folds=2, epochs=[1])
    (configs/"phase26.json").write_text(json.dumps(cfg))
    (configs/"simulation.json").write_text("{}")
    with threadpool_limits(limits=1):
        yield tmp_path


def test_seed_swap_never_unlocks_reserved_rows():
    data = fake()
    splits = make_target_splits(data.target_key)
    base = partitions(data.target_key, SimulationConfig())
    for seed in [2, 42, 99999]:
        cfg = SimulationConfig(split_seed=seed)
        a = partitions(data.target_key, cfg)
        b = partitions(data.target_key, replace(cfg, start_seed=4))
        assert not np.array_equal(base["eval_idx"], a["eval_idx"])
        np.testing.assert_array_equal(a["eval_idx"], b["eval_idx"])
        assert not np.array_equal(a["initial_idx"], b["initial_idx"])
        rows = np.r_[a["initial_idx"], a["candidate_idx"], a["eval_idx"]]
        np.testing.assert_array_equal(np.sort(rows), np.sort(np.r_[splits["train_idx"], splits["dev_idx"]]))
        assert not np.intersect1d(rows, splits["final_idx"]).size
    for kw in [dict(batch=0), dict(random_seeds=[]), dict(rounds=9), dict(split_seed=-1),
               dict(random_seeds=[1, 1]), dict(random_seeds=[2.0]), dict(random_seeds=[True]), dict(model="checkpoint"), dict(policy="unknown")]:
        with pytest.raises(ValueError):
            SimulationConfig(**kw)


@pytest.mark.parametrize("model", ["phase26", "phase30"])
def test_unrevealed_labels_cannot_affect_predictions_or_acquisitions(model, root):
    cfg = SimulationConfig(model=model)
    original = fake()
    a = Engine(original, cfg, root)
    # Alter every hidden outcome except the first revealed batch. After that
    # query the two valid visible sets must still induce the same next batch.
    a.step()
    first = a.history["selected"][0]["indices"]
    changed = fake()
    changed.delta[np.setdiff1d(a.pool, first)] *= -7
    changed.delta[a.eval_ids] *= -3
    changed.delta[make_target_splits(changed.target_key)["final_idx"]] = np.nan
    b = Engine(changed, cfg, root)
    b.step()
    assert a.settings == b.settings
    assert a.history["selected"] == b.history["selected"]
    for policy in POLICIES:
        def select(engine):
            return engine._predictor.select(engine._model, np.setdiff1d(a.pool, first),
                                            policy, 123, 2)[0]
        batch = select(a)
        assert len(set(batch)) == 20 and not np.intersect1d(batch, first).size
        np.testing.assert_array_equal(batch, select(b))
    np.testing.assert_array_equal(a._model.g.y, b._model.g.y)
    assert a.curves["selected"][1]["mae"] != b.curves["selected"][1]["mae"]


def test_reproducible_loop_reset_replay_and_switch(root, monkeypatch):
    monkeypatch.setattr(api, "load_dataset", lambda line, path: fake(line))
    s = api.SimulationService(root)
    assert s.get_simulation_status()["mode"] == "idle"
    events = []
    for i in range(2):
        assert s.initialize_simulation()["labelled"] == 300
        assert s.get_acquisition_history()["selected"] == []
        assert s.run_next_round()["labelled"] == 320
        summary = s.run_full_simulation(events.append)
        assert summary["complete"] and summary["n_rounds"] == 10
        assert len(s.get_learning_curves()["ridge"]) == 11
        assert s.get_evaluation_metrics()["uncertainty"]["raw"]["scatter"]
        assert events[-1]["labelled"] == 500
        with pytest.raises(RuntimeError):
            s.run_next_round()
        r = s.export_results()
        for arm, history in r["history"].items():
            indices = [j for b in history for j in b["indices"]]
            assert len(indices) == len(set(indices)) == 200
            assert not set(indices).intersection(r["evaluation_indices"])
            assert r["audit"][arm]["budget_respected"]
        if i:
            assert r["history"] == previous["history"] and r["summary"] == previous["summary"]
        previous = r
    path = root/"results.json"
    s.export_results(path)
    assert s.load_replay(path)["mode"] == "replay"
    assert s.get_baseline_comparison() == summary
    with pytest.raises(RuntimeError):
        s.run_next_round()
    r["history"]["selected"][0]["indices"][0] = r["evaluation_indices"][0]
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        s.load_replay(path)
    assert s.get_simulation_status()["mode"] == "idle"
    assert s.initialize_simulation(dataset="RPE1", split_seed=7)["dataset"] == "RPE1"
    assert s.get_acquisition_history()["selected"] == []
    assert s.get_simulation_status()["round"] == 0
    s.reset_simulation()
    with pytest.raises(RuntimeError):
        s.run_next_round()


@pytest.mark.parametrize("model", ["phase26", "phase30"])
def test_live_model_never_loads_a_checkpoint(model, root, monkeypatch):
    import torch

    def refuse(*args, **kwargs):
        raise AssertionError("A live simulation must not restore a supervised checkpoint")
    monkeypatch.setattr(torch, "load", refuse)
    engine = Engine(fake(), SimulationConfig(model=model), root)
    engine.step()
    assert engine.settings["checkpoint_loaded"] is False
    assert engine.settings["source"] == "refit_on_initial_labels"
    if model == "phase30":
        assert "calibrated_rank_equals_raw" in engine.settings


def test_unknown_arm_plot_and_replay_errors(root, monkeypatch, tmp_path):
    from virtualcell.simulation.plotting import plot_learning_curves
    monkeypatch.setattr(api, "load_dataset", lambda line, path: fake(line))
    s = api.SimulationService(root)
    s.initialize_simulation()
    s.run_next_round()
    with pytest.raises(ValueError):
        s.get_evaluation_metrics("nope")
    png = plot_learning_curves(s.get_learning_curves(), tmp_path/"curve.png", title="test")
    assert png.stat().st_size > 1000
    (tmp_path/"bad.json").write_text("{}")
    with pytest.raises(ValueError):
        s.load_replay(tmp_path/"bad.json")


def test_grouped_split_keeps_all_symbol_groups_apart():
    from virtualcell.challengers import symbol_keys
    d = fake()
    # Groups of three share symbol prefixes, with a different stem per group.
    d.target_symbol = np.array([f"{chr(65+i//(26*26))}{chr(65+i//26%26)}"
                                f"{chr(65+i%26)}{j}" for i in range(380) for j in range(3)])
    split = partitions(d.target_key, SimulationConfig(split_mode="grouped", split_seed=13),
                       d.target_symbol)
    tr = np.r_[split["initial_idx"], split["candidate_idx"]]
    q = split["eval_idx"]
    for k in symbol_keys(d.target_symbol):
        assert not np.intersect1d(k[tr], k[q]).size
    base = make_target_splits(d.target_key)
    np.testing.assert_array_equal(np.sort(np.r_[tr, q]), np.sort(np.r_[base["train_idx"], base["dev_idx"]]))
    assert len(tr) >= 500 and len(q) > 0


def test_prequery_details_and_strict_replay(root, monkeypatch):
    monkeypatch.setattr(api, "load_dataset", lambda line, path: fake(line))
    svc = api.SimulationService(root)
    assert SimulationConfig().model == SimulationConfig.from_file().model == "phase30"
    assert SimulationConfig().policy == SimulationConfig.from_file().policy == "calibrated_hybrid"
    svc.initialize_simulation()
    with pytest.raises(ValueError):
        svc.get_batch_details(1)
    svc.run_next_round()
    details = svc.get_batch_details(1)
    assert [b["index"] for b in details["batch"]] == svc.get_acquisition_history()["selected"][0]["indices"]
    assert len(details["batch"]) == 20
    assert sum(b["reason"] == "uniform exploration" for b in details["batch"]) == 4
    assert all(b["estimated_mae"] >= 0 and b["symbol"] for b in details["batch"])
    assert all(b["priority_weight"] is None for b in details["batch"][-4:])
    assert all(b["priority_weight"] > 0 for b in details["batch"][:16])
    assert svc.get_run_metadata()["settings"]["checkpoint_loaded"] is False
    record = svc.export_results(root/"trace.json")
    assert svc.load_replay(root/"trace.json", verify_dataset=True)["partition_verified"]
    assert svc.get_batch_details(1) == details
    score = record["curves"]["ridge"][0].pop("mae")
    (root/"missing-mae.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mae"):
        svc.load_replay(root/"missing-mae.json")
    record["curves"]["ridge"][0]["mae"] = score
    record["config"]["split_seed"] = 27
    (root/"altered.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="partition"):
        svc.load_replay(root/"altered.json", verify_dataset=True)
    record["audit"]["selected"]["labels_revealed"] = 999
    (root/"bad-budget.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="audit"):
        svc.load_replay(root/"bad-budget.json")


def test_run_cannot_continue_after_callback_swaps_dataset(root, monkeypatch):
    monkeypatch.setattr(api, "load_dataset", lambda line, path: fake(line))
    svc = api.SimulationService(root)
    svc.initialize_simulation()
    def switch(_):
        svc.initialize_simulation(dataset="RPE1")
    with pytest.raises(RuntimeError, match="replaced"):
        svc.run_full_simulation(switch)
    assert svc.get_simulation_status()["round"] == 0
    assert svc.get_simulation_status()["dataset"] == "RPE1"


def test_interactive_chart_only_refreshes_for_unfinished_live_runs(tmp_path):
    from virtualcell.simulation.plotting import plot_learning_curves
    view = tmp_path/"view.html"
    for mode, n, expected in [("live", 1, True), ("live", 11, False), ("replay", 3, False)]:
        curves = {k: [{"pds": .51} for _ in range(n)]
                  for k in ("selected", "ridge", "mean", "random:0")}
        plot_learning_curves(curves, mode=mode, view=view)
        html = view.read_text(encoding="utf-8")
        assert "data:image/png;base64," in html
        assert ('http-equiv="refresh"' in html) is expected
