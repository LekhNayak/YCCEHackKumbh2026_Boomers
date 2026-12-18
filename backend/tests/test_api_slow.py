"""Slow adapter tests: real Stage 1 and Stage 2 work on data/*.h5ad and checkpoints/.

Tests in a module share one session and run in file order. The ten-round test uses its own session.
"""
import json
import math
import uuid

import pytest

from backend import adapter as A  # noqa: F401

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def s1():
    return {"X-Session": f"slow-s1-{uuid.uuid4().hex}"}


@pytest.fixture(scope="module")
def s2():
    return {"X-Session": f"slow-s2-{uuid.uuid4().hex}"}


def ok(resp):
    assert resp.status_code == 200, resp.text
    return resp.json()


# --- Stage 1 -----------------------------------------------------------------------------
def test_stage1_load_k562_phase30(client, s1):
    body = ok(client.post("/api/prediction/load", json={"line": "K562", "name": "phase30"}, headers=s1))
    assert body["loaded"] is True
    assert body["name"] == "phase30"
    assert body["metadata"]["cell_line"] == "K562"


def test_stage1_targets(client, s1):
    targets = ok(client.get("/api/prediction/targets", headers=s1))["targets"]
    assert len(targets) == 309
    for row in targets:
        assert {"index", "key", "symbol"} <= set(row)


def test_stage1_run_first_development_row(client, s1):
    targets = ok(client.get("/api/prediction/targets", headers=s1))["targets"]
    idx = targets[0]["index"]
    body = ok(client.post("/api/prediction/run", json={"index": idx}, headers=s1))

    assert body["target"]["index"] == idx
    shifts = body["shifts"]
    assert len(shifts) == 100
    assert [abs(x["delta"]) for x in shifts] == sorted((abs(x["delta"]) for x in shifts), reverse=True)
    for entry in shifts:
        assert {"feature_index", "gene_id", "symbol", "delta", "is_self"} <= set(entry)

    assert {"mlp", "kernel"} <= set(body["members"])
    for name in ("mlp", "kernel"):
        assert len(body["members"][name]["values"]) == 100
    assert body["weights"] == {"mlp": 0.25, "kernel": 0.75}


def test_stage1_training_row_is_rejected(client, s1):
    resp = client.post("/api/prediction/run", json={"index": 1}, headers=s1)
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == "invalid"
    assert detail["message"] == "Training and protected final rows are excluded"


def test_stage1_uncertainty(client, s1):
    idx = ok(client.get("/api/prediction/targets", headers=s1))["targets"][0]["index"]
    body = ok(client.post("/api/prediction/uncertainty", json={"index": idx}, headers=s1))
    est = body["estimated_absolute_error"]
    assert math.isfinite(est["value"])
    assert 0 <= est["percentile"] <= 100
    assert len(body["signals"]) == 6


def test_stage1_mean_model_has_no_members(client, fresh_sid):
    ok(client.post("/api/prediction/load", json={"line": "K562", "name": "mean"}, headers=fresh_sid))
    idx = ok(client.get("/api/prediction/targets", headers=fresh_sid))["targets"][0]["index"]
    body = ok(client.post("/api/prediction/run", json={"index": idx}, headers=fresh_sid))
    assert body["members"] == {}
    assert body["members_unavailable_reason"]


# --- Stage 2: live run, shared across the first four tests --------------------------------
def test_stage2_initialize(client, s2):
    body = ok(client.post("/api/simulation/initialize", json={}, headers=s2))
    assert body["status"]["mode"] == "live"
    assert body["status"]["round"] == 0
    assert body["status"]["labelled"] == 300

    part = body["partition"]
    initial, pool, evaluation = set(part["initial"]), set(part["pool"]), set(part["evaluation"])
    assert len(part["initial"]) == 300
    assert initial.isdisjoint(pool) and initial.isdisjoint(evaluation) and pool.isdisjoint(evaluation)
    assert part["protected_final"] > 0


def test_stage2_two_steps_and_round_detail(client, s2):
    for expected_round, labelled in [(1, 320), (2, 340)]:
        event = ok(client.post("/api/simulation/step", headers=s2))["event"]
        assert event["round"] == expected_round
        assert event["labelled"] == labelled
        assert ok(client.get("/api/simulation/state", headers=s2))["status"]["labelled"] == labelled

    detail = ok(client.get("/api/simulation/round/1", headers=s2))
    batch = detail["batch"]
    assert len(batch) == 20
    assert [b["position"] for b in batch] == list(range(1, 21))
    assert len({b["index"] for b in batch}) == 20
    assert detail["oracle"]["labels_revealed"] == 20

    state = ok(client.get("/api/simulation/state", headers=s2))
    assert state["comparison"]["n_rounds"] == 2
    for arm, curve in state["curves"].items():
        assert len(curve) == 3, arm


def test_stage2_uncertainty_selected_and_ridge(client, s2):
    body = ok(client.get("/api/simulation/uncertainty", params={"arm": "selected", "round": 2}, headers=s2))
    assert {"raw", "calibrated"} <= set(body["uncertainty"])

    resp = client.get("/api/simulation/uncertainty", params={"arm": "ridge", "round": 2}, headers=s2)
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"]["code"] == "invalid"


def test_stage2_export_reset_and_replay_upload(client, s2):
    exported = client.post("/api/simulation/export", headers=s2)
    assert exported.status_code == 200, exported.text
    assert json.loads(exported.content)["schema"] == 1

    ok(client.post("/api/simulation/reset", headers=s2))
    assert ok(client.get("/api/simulation/state", headers=s2))["status"]["mode"] == "idle"

    files = {"file": ("exported.json", exported.content, "application/json")}
    replay = ok(client.post("/api/simulation/replay/upload", files=files, headers=s2))
    assert replay["status"]["mode"] == "replay"
    assert replay["status"]["round"] == 2
    assert replay["status"]["complete"] is False

    resp = client.post("/api/simulation/step", headers=s2)
    assert resp.status_code == 409, resp.text
    assert resp.json()["detail"]["code"] == "state"

    ok(client.post("/api/simulation/reset", headers=s2))


# --- Stage 2: full ten rounds in one session -----------------------------------------------
def test_stage2_ten_rounds(client, fresh_sid):
    ok(client.post("/api/simulation/initialize", json={}, headers=fresh_sid))
    for _ in range(10):
        ok(client.post("/api/simulation/step", headers=fresh_sid))

    state = ok(client.get("/api/simulation/state", headers=fresh_sid))
    assert state["status"]["round"] == 10
    assert state["status"]["complete"] is True
    assert state["status"]["labelled"] == 500

    seen = set()
    for r in range(1, 11):
        indices = [b["index"] for b in ok(client.get(f"/api/simulation/round/{r}", headers=fresh_sid))["batch"]]
        assert len(indices) == 20 and len(set(indices)) == 20, f"round {r}"
        assert seen.isdisjoint(indices), f"round {r} repeats an earlier index"
        seen.update(indices)
    assert len(seen) == 200
    assert seen <= set(state["partition"]["pool"])

    assert state["comparison"]["complete"] is True
    assert "selected" in state["comparison"]["metrics"]["pds"]["alc_auc"]

    resp = client.post("/api/simulation/step", headers=fresh_sid)
    assert resp.status_code == 409, resp.text
