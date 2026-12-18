"""Registry contract and optional local checkpoint reproduction on both panels."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from virtualcell.inference.registry import ModelRegistry, panel_digest
from virtualcell.services.datasets import FILES, load_dataset
from virtualcell.splits import make_target_splits


def fixture():
    n, width = 100, 50
    keys = np.array([f"key{i}" for i in range(n)])
    d = SimpleNamespace(cell_line="K562", fingerprint="test", target_key=keys,
                        gene_ensg=keys[:width].copy(), gene_symbol=keys[:width],
                        target_col=np.arange(n) % width, target_symbol=keys,
                        delta=np.random.default_rng(31).normal(size=(n, width)).astype("f"))
    cfg = {"panels": {"K562": {"fingerprint": "test", "order_sha256": panel_digest(d)}},
           "models": {"mean": {"kind": "mean", "version": "1"},
                      "ridge": {"kind": "ridge", "version": "1"},
                      "ensemble": {"kind": "ensemble", "version": "1", "members": ["mean", "ridge"]}}}
    return ModelRegistry(ROOT, cfg), d, make_target_splits(keys)


def test_registry_guards_and_swapping(tmp_path):
    registry, data, splits = fixture()
    q = splits["dev_idx"][:2]
    model = registry.load("ensemble", data)
    for idx in ([q[0], q[0]], [-1], [100], [1.5], [True], [], [[3]],
                splits["train_idx"], splits["final_idx"]):
        with pytest.raises(ValueError):
            model.predict(idx)
    parts = model.predict_members(q)
    np.testing.assert_allclose(model.predict(q), (parts["mean"] + parts["ridge"])/2)
    mix = registry.load("ensemble", data, {"mean": 3, "ridge": 1})
    np.testing.assert_allclose(mix.predict(q), .75*parts["mean"]+.25*parts["ridge"])
    mix.save(tmp_path/"local.json")
    reloaded = registry.load_reference(tmp_path/"local.json", data)
    np.testing.assert_array_equal(mix.predict(q), reloaded.predict(q))
    for bad in ({"mean": -1}, {}, {"ridge": 0}, {"ridge": np.inf}, {"ensemble": 1}):
        with pytest.raises(ValueError):
            registry.load("ensemble", data, bad)
    registry.register("alt", {"kind": "mean", "version": "2"})
    np.testing.assert_array_equal(registry.load("alt", data).predict(q), parts["mean"])
    with pytest.raises(ValueError):
        registry.register("alt", {"kind": "mean", "version": "2"})
    data.gene_ensg = data.gene_ensg[::-1]
    with pytest.raises(ValueError, match="order"):
        registry.load("ridge", data)
    data.cell_line = "RPE1"
    with pytest.raises(ValueError, match="fingerprint"):
        registry.load("ridge", data)


@pytest.mark.parametrize("line", FILES)
def test_local_checkpoint_parity_and_families(line):
    if not (ROOT/"data"/FILES[line]).exists():
        pytest.skip("Local H5AD unavailable")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        reg = ModelRegistry(ROOT)
        data = load_dataset(line)
        splits = make_target_splits(data.target_key)
        q = splits["dev_idx"][:3]
        for name, run, file in (
                ("phase30", "run_20261218T103835Z", "predictions_dev.npz"),
                ("phase27", "run_20261218T093532Z", "predictions_dev.npz"),
                ("phase26", "run_20261218T085512Z", "supervised_dev.npz")):
            expected = ROOT/"outputs"/name/run/line/file
            path = ROOT/reg.config["models"][name]["path"].format(line=line)
            if not path.exists() or not expected.exists():
                pytest.skip(f"Local {name} checkpoint or archive unavailable")
            model = reg.load(name, data)
            with np.load(expected, allow_pickle=False) as ref:
                np.testing.assert_array_equal(ref["indices"], splits["dev_idx"])
                np.testing.assert_allclose(model.predict(ref["indices"]), ref["prediction"],
                                           atol=2.e-5, rtol=2.e-5)
            pred, sigma, signals = model.predict_with_uncertainty(q)
            np.testing.assert_allclose(model.predict(q), pred)
            assert "family_gap" in signals
            assert (sigma is not None) == (name == "phase30")
            json.dumps(model.metadata, allow_nan=False)
            parts = model.predict_members(q)
            for key in ("mlp", "kernel") if name == "phase30" else (
                    ("xgboost",) if name == "phase27" else ()):
                np.testing.assert_allclose(reg.load(key, data).predict(q), parts[key])
