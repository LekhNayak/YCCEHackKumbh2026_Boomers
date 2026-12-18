"""Contract tests for configurable live MLP/kernel ensemble ratios.

Small synthetic-only tests; no dataset files or service launches are required.
"""
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from virtualcell.simulation.engine import Engine
from virtualcell.simulation.protocol import SimulationConfig


def synthetic(line="K562", seed=55):
    rng = np.random.default_rng(seed)
    n, width = 1140, 52
    return SimpleNamespace(cell_line=line, fingerprint=f"{line}-{seed}",
        target_key=np.arange(n), target_col=np.arange(n) % 25,
        target_symbol=np.array([f"T{i:04}" for i in range(n)]),
        delta=rng.standard_normal((n, width)).astype("f"),
        control_delta=rng.normal(0, .2, (18, width)).astype("f"))


@pytest.fixture
def root(tmp_path):
    (tmp_path / "configs").mkdir()
    cfg = json.loads((ROOT / "configs/phase26.json").read_text())
    cfg.update(folds=2, epochs=[1])
    (tmp_path / "configs/phase26.json").write_text(json.dumps(cfg))
    return tmp_path


@pytest.fixture(autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


def live_weights(line, ensemble, model="phase30", root=None):
    cfg = SimulationConfig(dataset=line, model=model, ensemble=ensemble)
    return Engine(synthetic(line), cfg, root).settings["weights"]


@pytest.mark.parametrize("line,ensemble,mlp", [
    ("K562", "dynamic", None),       # legacy/current Phase30 behavior
    ("K562", "stage1_ratio", .25),
    ("K562", "dataset_average", .45),
    ("K562", "conservative", .25),
    ("RPE1", "dataset_average", 0.),
    ("RPE1", "conservative", .10),
    ("K562", "kernel_only", 0.),
    ("RPE1", "kernel_only", 0.),
])
def test_named_ratios_are_recorded(line, ensemble, mlp, root):
    weights = live_weights(line, ensemble, root=root)
    if mlp is not None:
        assert weights["mlp"] == pytest.approx(mlp)
        assert weights["kernel"] == pytest.approx(1 - mlp)
    else:
        assert set(weights) == {"mlp", "kernel"}
        assert sum(weights.values()) == pytest.approx(1.)


def test_capped_reselects_only_allowed_ratios_from_oof_scores(root):
    weights = live_weights("K562", "capped", root=root)
    assert weights["mlp"] in (0., .25, .5)
    assert weights["kernel"] == pytest.approx(1 - weights["mlp"])


@pytest.mark.parametrize("kwargs", [
    {"ensemble": "unrecognized"},
    {"model": "phase26", "ensemble": "stage1_ratio"},
])
def test_invalid_or_phase26_ensemble_rejected(kwargs):
    with pytest.raises(ValueError):
        SimulationConfig(**kwargs)


def test_hidden_candidate_perturbations_do_not_change_capped_weight_or_query(root):
    cfg = SimulationConfig(ensemble="capped")
    a_data = synthetic()
    a = Engine(a_data, cfg, root)
    # Candidate outcomes are withheld; changing them must not affect initialization
    # weights or the next query. The test compares after one reveal in both engines.
    a.step()
    first = a.history["selected"][0]["indices"]
    b_data = synthetic()
    hidden = np.setdiff1d(a.pool, first)
    b_data.delta[hidden] *= -7
    b = Engine(b_data, cfg, root)
    b.step()
    assert a.settings["weights"] == b.settings["weights"]
    assert a.history["selected"] == b.history["selected"]


def test_offline_sweep_matches_independent_live_arm(root):
    from virtualcell.simulation.comparison import compare_split, comparison_rows
    from virtualcell.simulation.protocol import ENSEMBLES
    data = synthetic("K562")
    # compare_split is defined as a sweep around the calibrated Hybrid reference, so the
    # policy is stated here rather than inherited from the default, which is now `hybrid`.
    cfg = SimulationConfig(random_seeds=(0, 1), policy="calibrated_hybrid")
    record = compare_split(data, cfg, lambda *_: None, root)
    # Compare against the ordinary live service with the fixed 25/75 mix.
    live = Engine(data, SimulationConfig(ensemble="stage1_ratio", random_seeds=(0, 1),
                                        policy="calibrated_hybrid"), root)
    for _ in range(10):
        live.step()
    assert record["selected"]["0.25"]["batches"] == [r["indices"] for r in live.history["selected"]]
    for seed in ("0", "1"):
        assert record["random"][seed]["batches"] == [r["indices"] for r in live.history["random:" + seed]]
        for key in ("mae", "pds"):
            assert [r[key] for r in record["random"][seed]["curves"]["0.25"]] == [
                r[key] for r in live.curves["random:"+seed]]
    rows = comparison_rows(record, "synthetic")
    assert [r["ensemble"] for r in rows] == list(ENSEMBLES)
    assert rows[0]["vs_dynamic"] == rows[0]["gain_vs_dynamic"] == 0
    assert rows[1]["pds_auc"] == live.results()["summary"]["alc_auc"]["selected"]
    assert rows[1]["random_auc"] == live.results()["summary"]["random_auc_mean"]
    assert rows[1]["gain"] == rows[3]["gain"]
