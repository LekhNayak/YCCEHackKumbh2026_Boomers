"""Fast adapter tests: no model fitting. Run with -m "not slow"."""
import json
import threading
import uuid

import numpy as np
import pytest

from backend import adapter as A
from backend import app as backend_app  # noqa: F401  (ensures the app module is imported)


@pytest.fixture(scope="module")
def hdr():
    # One session per module; the module shares the adapter's process-wide session table.
    return {"X-Session": f"fast-{uuid.uuid4().hex}"}


def assert_error(resp, status, code):
    assert resp.status_code == status, resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == code
    assert detail["message"]
    return detail


def assert_idle(client, hdr):
    body = client.get("/api/simulation/state", headers=hdr).json()
    assert body["status"]["mode"] == "idle"
    assert body["busy"] is None


# --- general -----------------------------------------------------------------------------
def test_health(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert set(body["data_files"]) == {"K562", "RPE1"}
    assert set(body["checkpoints"]) == {"K562", "RPE1"}


def test_config(client, hdr):
    resp = client.get("/api/config", headers=hdr)
    assert resp.status_code == 200
    cfg = resp.json()
    assert cfg["fixed"] == {"initial": 300, "batch": 20, "rounds": 10}
    assert set(cfg["datasets"]) == {"K562", "RPE1"}
    assert len(cfg["policies"]) == 9
    assert set(cfg["models"]) == {"phase26", "phase30"}
    assert cfg["ensembles"]
    assert {"K562", "RPE1"} <= set(cfg["prediction_models"])
    assert cfg["prediction_models"]["K562"]


@pytest.mark.parametrize("headers", [
    {},
    {"X-Session": "short"},
    {"X-Session": "has spaces in it!"},
    {"X-Session": "x" * 65},
])
def test_missing_or_invalid_session_is_400(client, headers):
    assert_error(client.get("/api/simulation/state", headers=headers), 400, "invalid")


def test_replays_is_a_list(client):
    resp = client.get("/api/simulation/replays")
    assert resp.status_code == 200
    assert isinstance(resp.json()["replays"], list)


# --- Stage 2 while idle ------------------------------------------------------------------
def test_state_when_idle(client, hdr):
    body = client.get("/api/simulation/state", headers=hdr).json()
    assert body["status"]["mode"] == "idle"
    assert body["busy"] is None
    assert body["error"] is None


@pytest.mark.parametrize("payload, needle", [
    ({"policy": "nope"}, "policy"),
    ({"random_seeds": []}, "at least one random seed"),
    ({"random_seeds": [1, 1]}, "distinct"),
    ({"split_seed": -1}, "unsigned"),
    ({"dataset": "HeLa"}, "unknown dataset"),
])
def test_initialize_rejects_bad_input(client, hdr, payload, needle):
    detail = assert_error(client.post("/api/simulation/initialize", json=payload, headers=hdr), 400, "invalid")
    assert needle.lower() in detail["message"].lower()
    assert_idle(client, hdr)


def test_step_while_idle_is_409(client, hdr):
    detail = assert_error(client.post("/api/simulation/step", headers=hdr), 409, "state")
    assert "Initialize" in detail["message"]


def test_export_while_idle_is_409(client, hdr):
    assert_error(client.post("/api/simulation/export", headers=hdr), 409, "state")


@pytest.mark.parametrize("n", [0, 1, 10])
def test_round_detail_while_idle_is_4xx(client, hdr, n):
    resp = client.get(f"/api/simulation/round/{n}", headers=hdr)
    assert resp.status_code in (400, 409), resp.text
    assert resp.json()["detail"]["code"] in ("invalid", "state")


@pytest.mark.parametrize("rid", ["../../../etc/passwd", "..\\..\\x", "../../../configs/simulation.json"])
def test_replay_id_cannot_escape_replay_root(client, hdr, rid):
    assert_error(client.post("/api/simulation/replay", json={"id": rid}, headers=hdr), 400, "invalid")
    assert_idle(client, hdr)


def test_upload_garbage_is_400_and_stays_idle(client, hdr):
    files = {"file": ("r.json", b"not json", "application/json")}
    assert_error(client.post("/api/simulation/replay/upload", files=files, headers=hdr), 400, "invalid")
    assert_idle(client, hdr)


@pytest.mark.parametrize("data", [b'{"schema": 2, "mode": "live"}', b'{"hello": 1}', b"[]"])
def test_upload_wrong_schema_is_400_and_stays_idle(client, hdr, data):
    files = {"file": ("r.json", data, "application/json")}
    assert_error(client.post("/api/simulation/replay/upload", files=files, headers=hdr), 400, "invalid")
    assert_idle(client, hdr)


# --- Stage 1 before a model is loaded ----------------------------------------------------
def test_prediction_run_before_load_is_409(client, fresh_sid):
    assert_error(client.post("/api/prediction/run", json={"index": 0}, headers=fresh_sid), 409, "state")


# --- job queues ---------------------------------------------------------------------------
def test_running_simulation_job_never_blocks_stage1_or_state(client, hdr):
    release = threading.Event()
    session = A.get_session(hdr["X-Session"])
    future = session.start("simulation.step", lambda: release.wait(30))
    try:
        state = client.get("/api/simulation/state", headers=hdr)
        assert state.status_code == 200 and state.json()["busy"]["op"] == "simulation.step"
        # Stage 1 reads answer at once: no 409 busy, whatever the simulation is doing
        assert client.get("/api/prediction/state", headers=hdr).json()["busy"] is None
        assert_error(client.get("/api/prediction/targets", headers=hdr), 409, "state")
    finally:
        release.set()
        future.result(timeout=30)
    assert client.get("/api/simulation/state", headers=hdr).json()["busy"] is None


def test_jobs_in_one_lane_queue_in_order_instead_of_failing(client, hdr):
    release, order = threading.Event(), []
    session = A.get_session(hdr["X-Session"])
    first = session.start("simulation.step", lambda: (release.wait(30), order.append(1)))
    second = session.start("simulation.reset", lambda: order.append(2))
    try:
        busy = client.get("/api/simulation/state", headers=hdr).json()["busy"]
        assert busy["op"] == "simulation.step" and busy["queued"] == 1
    finally:
        release.set()
        first.result(timeout=30)
        second.result(timeout=30)
    assert order == [1, 2]


# --- clean() -----------------------------------------------------------------------------
def test_clean_makes_payloads_json_safe():
    raw = {
        "f32": np.float32(1.5), "i64": np.int64(3), "flag": np.bool_(False),
        "arr": np.array([1.0, np.nan, np.inf]), "nan": float("nan"), "neginf": -np.inf,
        "nested": [(np.int32(2), {"x": np.float64("nan")})], "text": "ok", "none": None,
    }
    out = A.clean(raw)
    assert out == {
        "f32": 1.5, "i64": 3, "flag": False, "arr": [1.0, None, None], "nan": None, "neginf": None,
        "nested": [[2, {"x": None}]], "text": "ok", "none": None,
    }
    assert type(out["f32"]) is float and type(out["i64"]) is int and type(out["flag"]) is bool
    json.dumps(out, allow_nan=False)
