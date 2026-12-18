"""Smoke checks for resumable ensemble reporting, without model training."""
import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ensemble_jobs as jobs
import phase25_jobs as workers


def test_status_file_lock_retry(tmp_path, monkeypatch):
    original = workers.os.replace
    attempts = []

    def locked(source, dest):
        attempts.append(dest)
        if len(attempts) < 3:
            raise PermissionError("file held by reader")
        original(source, dest)

    dest = tmp_path / "status.json"
    monkeypatch.setattr(workers.os, "replace", locked)
    workers.write(dest, {"round": 4})
    assert workers.read(dest) == {"round": 4}
    assert len(attempts) == 3


def test_recovery_status_and_duplicate_guard(tmp_path, capsys):
    heartbeat = workers.now().isoformat()
    workers.write(tmp_path / "job.json", dict(heartbeat=heartbeat, state="failed",
                  active={}, exit_codes={"K562": 1, "RPE1": 0}))
    workers.write(tmp_path / "recovery.json", dict(heartbeat=heartbeat, attempts={"K562": 1},
                  pid=5, active={"K562": 6}, exit_codes={}))
    workers.status(tmp_path)
    status = json.loads(capsys.readouterr().out)
    assert status["active"] == {"K562": 6}
    assert status["state"] == "running" and status["exit_codes"] == {"RPE1": 0}
    with pytest.raises(SystemExit, match="replacement worker"):
        workers.supervise(tmp_path)


def test_report_splits_cohorts_and_handles_ties(tmp_path):
    dest = tmp_path / "K562"
    dest.mkdir()
    for seed, cohort, diff in [(10, "fresh", 0.), (11, "historical", .01)]:
        row = dict.fromkeys("mlp pds_auc random_auc gain ridge_auc mae_auc final_pds final_gain "
                            "final_mae rho sign_proxy pearson_proxy".split(), 0.)
        row.update(dataset="K562", seed=seed, cohort=cohort, ensemble="capped",
                   vs_dynamic=diff, gain_vs_dynamic=diff, rho=None)
        jobs.write(dest / f"split_{seed}.json", {"rows": [row]})
    jobs.report(tmp_path)
    results = {r["cohort"]: r for r in jobs.read(tmp_path / "summary.json")}
    assert results["fresh"]["vs_dynamic"] == 0.
    assert results["historical"]["vs_dynamic"] == .01
    assert results["all"]["vs_dynamic"] == .005
    assert results["all"]["beats_dynamic"] == results["all"]["ties_dynamic"] == 1
    assert results["all"]["rho"] is None
    assert len(list(csv.DictReader((tmp_path / "per_seed.csv").read_text().splitlines()))) == 2
