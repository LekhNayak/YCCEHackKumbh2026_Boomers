"""Reload every frozen Phase 3.0 checkpoint and reproduce its archived predictions.

This is the health check an inference service should run at startup: load the
checkpoint, rebuild it against the matching archive and prove that the restored
model emits the same development predictions that were scored.
"""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from virtualcell.data import load_perturbation_data
from virtualcell.phase30.model import Phase30Model
from run_phase25 import FILES


def check(line, checkpoint, predictions, data_dir, tol=2e-5):
    d = load_perturbation_data(str(data_dir / FILES[line]), line, fixed_panel=True)
    model = Phase30Model.load(checkpoint, d)
    with np.load(predictions, allow_pickle=False) as saved:
        idx, expected = saved["indices"], saved["prediction"]
        keys = saved["target_key"].astype(str)
    np.testing.assert_array_equal(keys, d.target_key[idx].astype(str))
    got = model.predict(idx)
    np.testing.assert_allclose(got, expected, atol=tol, rtol=tol)
    _, sigma, feats = model.predict_with_uncertainty(idx[:32])
    members = model.predict_members(idx[:32])
    assert sigma.shape == (32,) and np.isfinite(sigma).all()
    assert set(members) == set(model.weights)
    return {"line": line, "n_rows": int(len(idx)),
            "max_abs_difference": float(np.abs(got-expected).max()),
            "families": sorted(members), "weights": model.weights,
            "correction": model.correction, "uncertainty_signals": sorted(feats),
            "checkpoint_bytes": os.path.getsize(checkpoint),
            "fingerprint": d.fingerprint, "reproduced": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="run_20261218T103835Z")
    ap.add_argument("--checkpoints", type=Path, default=ROOT/"checkpoints/phase30")
    ap.add_argument("--data-dir", type=Path, default=ROOT/"data")
    args = ap.parse_args()
    torch.set_num_threads(1)
    results = []
    for line in FILES:
        checkpoint = args.checkpoints / line / "model.pt"
        predictions = ROOT/"outputs/phase30"/args.run/line/"predictions_dev.npz"
        if not checkpoint.exists() or not predictions.exists():
            print(f"skip {line}: missing checkpoint or archived predictions")
            continue
        results.append(check(line, checkpoint, predictions, args.data_dir))
        print(json.dumps(results[-1], indent=2))
    if not results:
        raise SystemExit("Nothing verified.")
    (args.checkpoints / "verification.json").write_text(
        json.dumps({"run": args.run, "checks": results}, indent=2), encoding="utf-8")
    print("all checkpoints reproduced their archived predictions")


if __name__ == "__main__":
    main()
