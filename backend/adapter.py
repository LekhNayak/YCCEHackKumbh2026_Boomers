"""Thin session adapter over the in-process Prediction and Simulation services.

Nothing here computes a prediction or a metric: it calls the existing services, trims
their payloads for the browser and caches what the browser may ask for while a CPU job
is running (the services hold a lock for the whole of a fit).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # the live engine expects single-thread BLAS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from virtualcell.services.datasets import FILES, load_dataset  # noqa: E402
from virtualcell.services.prediction_service import PredictionService  # noqa: E402
from virtualcell.services.simulation_service import SimulationService  # noqa: E402
from virtualcell.simulation.protocol import ENSEMBLES, MODELS, POLICIES, SimulationConfig  # noqa: E402
from virtualcell.splits import make_target_splits  # noqa: E402

RUNTIME = ROOT / "backend" / "runtime"
REPLAY_ROOT = ROOT / "outputs" / "live_demo"
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
METRICS = ("pds", "mae", "des_surrogate", "delta_pearson_degs")
MAX_UPLOAD = 48 * 1024 * 1024
FIXED = {"initial": 300, "batch": 20, "rounds": 10}
CHECKPOINT_LINES = {"K562", "RPE1"}


def clean(x):
    """JSON-safe copy: numpy scalars to python, non-finite floats to null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class Unavailable(Exception):
    def __init__(self, message, requires):
        super().__init__(message)
        self.requires = requires


# ---------------------------------------------------------------------------------------
# availability and static config
# ---------------------------------------------------------------------------------------
def availability():
    data = {k: (ROOT / "data" / f).exists() for k, f in FILES.items()}
    ckpt = {k: (ROOT / "checkpoints" / "phase30" / k / "model.pt").exists() for k in FILES}
    return data, ckpt


#: Models served straight from the archive, with no checkpoint on disk.
NO_CHECKPOINT = ("mean", "ridge", "vcnext")
#: Models that read the OTHER cell line as a frozen prior, so both archives must be present.
PAIRED = ("vcnext",)


def require(line, checkpoint=False, paired=False):
    if line not in FILES:
        raise ValueError(f"Unknown dataset: {line}")
    missing = []
    for need in (line, *([l for l in FILES if l != line] if paired else [])):
        if not (ROOT / "data" / FILES[need]).exists():
            missing.append(f"data/{FILES[need]}")
    if checkpoint and not (ROOT / "checkpoints" / "phase30" / line / "model.pt").exists():
        missing.append(f"checkpoints/phase30/{line}/model.pt")
    if missing:
        raise Unavailable(f"Required files are missing for {line}: {', '.join(missing)}", missing)


def servable(line, name):
    """True when `name` could be loaded for `line` right now. Same test `load_model` applies."""
    try:
        require(line, checkpoint=name not in NO_CHECKPOINT, paired=name in PAIRED)
        return True
    except (Unavailable, ValueError):
        return False


def recommended_model(line, names):
    """The best model for `line` whose files are present.

    The ranking lives in `configs/inference.json` -> `preferred`, best first, measured on the
    development partition; see docs/MODEL_LEADERBOARD.md. Nothing in the backend or the
    dashboard names a model directly, so dropping a checkpoint in or taking one out changes
    what is served without a code edit. Falls back to whatever is registered and servable,
    then to the first registered name, so this never returns None for a non-empty registry.
    """
    cfg = json.loads((ROOT / "configs" / "inference.json").read_text(encoding="utf-8-sig"))
    known = set(names)
    ranked = [n for n in cfg.get("preferred", []) if n in known]
    for name in [*ranked, *[n for n in names if n not in ranked]]:
        if servable(line, name):
            return name
    return names[0] if names else None


def config_payload():
    data, ckpt = availability()
    defaults = json.loads((ROOT / "configs" / "simulation.json").read_text(encoding="utf-8-sig"))
    ps = PredictionService(ROOT)
    pred_models = {line: ps.list_models(line) for line in ps.list_datasets()}
    return {
        "datasets": ps.list_datasets(),
        "policies": list(POLICIES),
        "models": list(MODELS),
        "ensembles": list(ENSEMBLES),
        "split_modes": ["random", "grouped"],
        "fixed": FIXED,
        "defaults": defaults,
        "prediction_models": pred_models,
        "recommended_model": {line: recommended_model(line, [m["name"] for m in ms])
                              for line, ms in pred_models.items()},
        "data_files": data,
        "checkpoints": ckpt,
        "seed_max": 2**32 - 1,
    }


# ---------------------------------------------------------------------------------------
# session
# ---------------------------------------------------------------------------------------
class Lane:
    """One worker with a queue. Jobs wait their turn instead of being refused."""
    def __init__(self, name):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self.ops = []              # queued and running ops; ops[0] is the one running
        self.lock = threading.Lock()

    @property
    def busy(self):
        with self.lock:
            return {"op": self.ops[0][0], "since": self.ops[0][1], "queued": len(self.ops) - 1} if self.ops else None


class Session:
    def __init__(self, sid):
        self.id = sid
        self.pred = PredictionService(ROOT)
        self.sim = SimulationService(ROOT)
        # Stage 1 and Stage 2 are independent services, so each gets its own queue: a model
        # load never makes the simulation wait, and a simulation round never blocks a prediction.
        self.lanes = {"prediction": Lane(f"vc-p-{sid[:6]}"), "simulation": Lane(f"vc-s-{sid[:6]}")}
        self.touched = time.time()
        self.last_error = None
        self.chat = {"flags": 0, "last": 0.0, "blocked_until": 0.0}   # misuse counter and rate limit
        self.reset_caches()
        self.pred_loaded = None       # {"line", "name", "metadata"}
        self.targets = None           # development targets of the loaded line, cached at load
        self.eval_cache = {}          # (line, name) -> evaluate_development result
        self.unc_population = {}      # (line, name) -> table
        self.replay_source = None     # label of the loaded replay file

    @property
    def busy(self):
        """Simulation lane: what the Lab recovers from after a refresh."""
        return self.lanes["simulation"].busy

    @property
    def pred_busy(self):
        return self.lanes["prediction"].busy

    def reset_caches(self):
        self.snap = {"status": {"mode": "idle", "round": 0, "complete": False}}
        self.round_cache = {}
        self.unc_cache = {}

    def start(self, op, fn):
        """Queue fn on the lane for its op. The worker clears its own entry, so a browser that
        refreshes mid-round can reconnect and watch the same job finish."""
        lane = self.lanes["prediction" if op.startswith("prediction.") else "simulation"]
        entry = (op, time.time())
        with lane.lock:
            lane.ops.append(entry)

        def job():
            if lane is self.lanes["simulation"]:
                self.last_error = None
            try:
                return fn()
            except BaseException as err:  # noqa: BLE001 - recorded, then re-raised to the caller
                if op.startswith("simulation."):  # prediction errors reach the caller directly
                    self.last_error = {"op": op, "message": str(err), "type": type(err).__name__}
                raise
            finally:
                with lane.lock:
                    lane.ops.remove(entry)

        return lane.pool.submit(job)


_sessions: dict[str, Session] = {}
_lock = threading.Lock()


def get_session(sid) -> Session:
    if not SESSION_ID.match(sid or ""):
        raise ValueError("Missing or invalid X-Session header")
    with _lock:
        s = _sessions.get(sid)
        if s is None:
            while len(_sessions) >= 6:
                idle = [k for k, v in _sessions.items() if not v.busy and not v.pred_busy]
                if not idle:
                    raise RuntimeError("Too many active sessions")
                victim = min(idle, key=lambda k: _sessions[k].touched)
                [lane.pool.shutdown(wait=False) for lane in _sessions.pop(victim).lanes.values()]
            s = _sessions[sid] = Session(sid)
        s.touched = time.time()
        return s


# ---------------------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------------------
def pred_state(s):
    return {"loaded": False} if s.pred_loaded is None else {"loaded": True, **s.pred_loaded}


def load_model(s, line, name):
    require(line, checkpoint=name not in NO_CHECKPOINT, paired=name in PAIRED)
    s.pred_loaded = s.targets = None
    meta = s.pred.load_model(line, name)
    s.targets = s.pred.list_development_targets()  # cached: listing never waits for a job
    s.pred_loaded = {"line": line, "name": name, "metadata": meta}
    return {"loaded": True, **s.pred_loaded}


def pred_targets(s):
    if s.pred_loaded is None or s.targets is None:
        raise RuntimeError("Load a model before listing targets.")
    return {"line": s.pred_loaded["line"], "targets": s.targets}


def _stats(v):
    v = np.asarray(v, dtype=float)
    return {"l2": float(np.linalg.norm(v)), "mean_abs": float(np.abs(v).mean())}


def run_prediction(s, index, limit):
    if type(index) is not int:
        raise ValueError("index must be an integer development row")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    p = s.pred
    row = p.get_predicted_shifts([index], 100)[0]
    final = np.asarray(p.predict([index])["delta"][0], dtype=float)
    cols = [x["feature_index"] for x in row["shifts"]]
    members, reason = {}, None
    try:
        raw = p.get_member_predictions([index])
    except (NotImplementedError, AttributeError, KeyError) as err:
        raw, reason = {}, f"This model exposes no separate members ({type(err).__name__})"
    if len(raw) < 2:  # a single model is not a decomposition
        raw = {}
    for name, res in raw.items():
        vec = np.asarray(res["delta"][0], dtype=float)
        denom = np.linalg.norm(vec) * np.linalg.norm(final)
        members[name] = {"values": vec[cols].tolist(), **_stats(vec),
                         "cosine_to_final": float(vec @ final / denom) if denom else None}
    if not members and reason is None:
        reason = "This model has no separate ensemble members"
    meta = p.get_model_metadata()
    return clean({
        "target": {"index": row["index"], "key": row["key"], "symbol": row["symbol"]},
        "cell_line": s.pred_loaded["line"], "model": meta["name"], "version": meta["version"],
        "metadata": meta, "weights": meta.get("weights"), "correction": meta.get("correction"),
        "n_features": meta["n_features"],
        "shifts": row["shifts"], "final": _stats(final),
        "final_values": [float(final[c]) for c in cols],
        "members": members, "members_unavailable_reason": None if members else reason,
        "estimated_error_available": meta["uncertainty"] == "calibrated estimated MAE",
        "status": "ok",
    })


def _population(s, key):
    """Estimated error and raw signals for every development row, to place one target among them."""
    if key in s.unc_population:
        return s.unc_population[key]
    ids = s.pred.development_indices()
    est, signals = [], {}
    for chunk in np.array_split(np.asarray(ids), max(1, len(ids) // 32)):
        res = s.pred.get_uncertainty(chunk.tolist())
        est.extend(res["estimated_absolute_error"] or [])
        for name, vals in res["signals"].items():
            signals.setdefault(name, []).extend(vals)
    s.unc_population[key] = {"index": ids, "estimated_absolute_error": est, "signals": signals}
    return s.unc_population[key]


def run_uncertainty(s, index):
    p = s.pred
    res = p.get_uncertainty([index])
    meta = p.get_model_metadata()
    key = (s.pred_loaded["line"], s.pred_loaded["name"])
    pop = _population(s, key)
    pos = pop["index"].index(index)

    def stat(values, v):
        a = np.asarray(values, dtype=float)
        return {"value": v, "percentile": float((a < v).mean() * 100) if len(a) else None,
                "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max()),
                "quantiles": np.quantile(a, np.linspace(0, 1, 21)).tolist()} if len(a) else None

    est = res["estimated_absolute_error"]
    signals = {k: stat(pop["signals"][k], v[0]) for k, v in res["signals"].items() if k in pop["signals"]}
    return clean({
        "index": index, "model": meta["name"], "uncertainty_kind": meta["uncertainty"],
        "estimated_absolute_error": None if est is None else stat(pop["estimated_absolute_error"], est[0]),
        "signals": signals, "population_size": len(pop["index"]), "position": pos,
    })


def run_evaluation(s):
    if s.pred_loaded is None:
        raise RuntimeError("Load a model before scoring the development panel.")
    key = (s.pred_loaded["line"], s.pred_loaded["name"])
    if key not in s.eval_cache:
        started = time.time()
        res = s.pred.evaluate_development()
        res["seconds"] = time.time() - started
        s.eval_cache[key] = clean(res)
    return s.eval_cache[key]


# ---------------------------------------------------------------------------------------
# Stage 2
# ---------------------------------------------------------------------------------------
_counts_file = RUNTIME / "dataset_counts.json"


def dataset_counts(line, data=None):
    """Row totals and the size of the locked final split. Counts only, never labels."""
    RUNTIME.mkdir(parents=True, exist_ok=True)
    cache = json.loads(_counts_file.read_text()) if _counts_file.exists() else {}
    if line not in cache:
        data = data or load_dataset(line, ROOT)
        cache[line] = {"total": int(len(data.target_key)),
                       "protected_final": int(len(make_target_splits(data.target_key)["test_idx"]))}
        _counts_file.write_text(json.dumps(cache))
    return cache[line]


def _partition(s):
    sim = s.sim
    if sim._engine is not None:
        e = sim._engine
        initial, pool, evals = e.initial.tolist(), e.pool.tolist(), e.eval_ids.tolist()
        dataset = e.config.dataset
        counts = dataset_counts(dataset, sim._data.get(dataset))
    else:
        r = sim._record
        initial, pool, evals = r["initial_indices"], r["pool_indices"], r["evaluation_indices"]
        dataset = r["config"]["dataset"]
        counts = dataset_counts(dataset)
    used = len(initial) + len(pool) + len(evals)
    return {"dataset": dataset, "total": counts["total"], "protected_final": counts["protected_final"],
            "reserved_other": counts["total"] - counts["protected_final"] - used,
            "initial": initial, "pool": pool, "evaluation": evals}


def _scalar_diag(diag):
    return {k: v for k, v in diag.items() if isinstance(v, (int, float, str, bool)) or v is None}


def build_state(s):
    sim = s.sim
    status = sim.get_simulation_status()
    out = {"status": status}
    if status["mode"] == "idle":
        s.snap = out
        return out
    meta = sim.get_run_metadata()
    hist = sim.get_acquisition_history()
    curves = sim.get_learning_curves()
    if "partition" not in s.snap or s.snap.get("_mode") != status["mode"]:
        part = _partition(s)
    else:
        part = s.snap["partition"]
    sel = hist["selected"]
    rounds = [{"round": r["round"], "labelled": r["labelled"], "new": len(r["indices"]),
               "indices": r["indices"], "diagnostics": _scalar_diag(r["diagnostics"])} for r in sel]
    out.update(
        _mode=status["mode"], config=meta["config"], settings=meta["settings"],
        fingerprint=meta["fingerprint"], curves=curves, comparison=sim.get_baseline_comparison(),
        rounds=rounds, partition=part, replay_source=s.replay_source if status["mode"] == "replay" else None,
        random_arms=[a for a in curves if a.startswith("random:")], fixed=FIXED,
    )
    out = clean(out)
    s.snap = out
    return out


def public_state(s):
    snap = {k: v for k, v in s.snap.items() if not k.startswith("_")}
    return {**snap, "busy": s.busy, "error": s.last_error}


def initialize(s, opts):
    cfg = SimulationConfig.from_file(ROOT / "configs" / "simulation.json", **{
        k: (tuple(v) if k == "random_seeds" else v) for k, v in opts.items()})
    require(cfg.dataset, paired=cfg.model in PAIRED)
    s.reset_caches()
    s.replay_source = None
    s.sim.initialize_simulation(cfg)
    return build_state(s)


def step(s):
    event = s.sim.run_next_round()
    build_state(s)
    n = event["round"]
    s.round_cache[n] = _round_detail(s, n)
    return {"event": clean(event)}


def reset(s):
    s.sim.reset_simulation()
    s.reset_caches()
    s.replay_source = None
    return build_state(s)


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _oracle(s):
    sim = s.sim
    try:
        if sim._engine is not None:
            return sim._engine._arms["selected"].oracle.audit()
        return sim._record["audit"]["selected"]
    except (KeyError, AttributeError):
        return None


def _round_detail(s, n):
    sim = s.sim
    detail = sim.get_batch_details(n)
    curves = sim.get_learning_curves()
    randoms = [a for a in curves if a.startswith("random:")]

    def at(arm, i):
        return {m: curves[arm][i][m] for m in METRICS}

    def rnd(i):
        return {m: _mean([curves[a][i][m] for a in randoms]) for m in METRICS}

    before, after = at("selected", n - 1), at("selected", n)
    r_after = rnd(n)
    diag = _scalar_diag(sim.get_acquisition_history()["selected"][n - 1]["diagnostics"])
    return clean({
        **detail, "labelled": FIXED["initial"] + FIXED["batch"] * n,
        "newly_labelled": len(detail["batch"]), "diagnostics": diag,
        "scores": {"before": before, "after": after, "random_before": rnd(n - 1), "random_after": r_after,
                   "selected_minus_random": {m: None if after[m] is None or r_after[m] is None
                                             else after[m] - r_after[m] for m in METRICS},
                   "n_random_arms": len(randoms)},
        # the audit is run-level in a replay: restate it as of this round
        "oracle": (lambda a: None if a is None else {**a, "rounds_completed": n,
                   "labels_revealed": FIXED["batch"] * n})(_oracle(s)),
    })


def round_detail(s, n):
    if n not in s.round_cache:
        s.round_cache[n] = _round_detail(s, n)
    return s.round_cache[n]


def sim_uncertainty(s, arm, n):
    key = (arm, n)
    if key not in s.unc_cache:
        row = s.sim.get_evaluation_metrics(arm, n)
        if "uncertainty" not in row:
            raise ValueError(f"No uncertainty diagnostics are recorded for arm {arm!r}")
        s.unc_cache[key] = clean({"arm": arm, "round": n, "uncertainty": row["uncertainty"],
                                  "metadata": row["metadata"]})
    return s.unc_cache[key]


# ---------------------------------------------------------------------------------------
# replay and export (files live in an application-controlled directory)
# ---------------------------------------------------------------------------------------
def list_replays():
    out = []
    if REPLAY_ROOT.exists():
        for f in sorted(REPLAY_ROOT.rglob("*.json")):
            if f.name in ("benchmark.json", "summary.json") or f.name.endswith("_comparison.json"):
                continue
            if f.stat().st_size < 100_000:
                continue  # replays carry per-row scatter; small files are summaries
            rel = f.relative_to(REPLAY_ROOT).as_posix()
            out.append({"id": rel, "label": rel[:-5], "size_mb": round(f.stat().st_size / 1e6, 1)})
    return out


def _session_dir(s, kind):
    d = RUNTIME / kind / s.id
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_replay_file(s, source: Path, label, verify):
    """Copy to our own folder first, then let the existing loader validate the copy."""
    s.reset_caches()
    dest = _session_dir(s, "replays") / f"{uuid.uuid4().hex}.json"
    shutil.copyfile(source, dest)
    try:
        s.sim.load_replay(dest, verify_dataset=verify)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    s.replay_source = label
    s.snap = {"status": s.sim.get_simulation_status()}
    return build_state(s)


def load_replay_id(s, rid, verify):
    src = (REPLAY_ROOT / rid).resolve()
    if REPLAY_ROOT.resolve() not in src.parents or src.suffix != ".json" or not src.is_file():
        raise ValueError("Unknown replay")
    return load_replay_file(s, src, rid[:-5], verify)


def save_upload(s, data: bytes):
    if len(data) > MAX_UPLOAD:
        raise ValueError("Replay file is too large")
    tmp = _session_dir(s, "uploads") / f"{uuid.uuid4().hex}.json"
    tmp.write_bytes(data)
    return tmp


def export_file(s):
    st = s.sim.get_simulation_status()
    if st["mode"] == "idle":
        raise RuntimeError("Initialize a live simulation or load a replay before exporting")
    name = f"{st['mode']}_{st.get('dataset', 'run')}_{time.strftime('%Y%m%d_%H%M%S')}_r{st['round']}.json"
    path = _session_dir(s, "exports") / name
    s.sim.export_results(path)
    return path, name


# ---------------------------------------------------------------------------------------
# archived benchmarks (read from the repository's own result files)
# ---------------------------------------------------------------------------------------
def benchmarks():
    sources = []
    for f in sorted(REPLAY_ROOT.glob("*/benchmark.json")):
        sources.append({"id": f.parent.name, "path": f.relative_to(ROOT).as_posix(),
                        "data": json.loads(f.read_text(encoding="utf-8-sig"))})
    summary = REPLAY_ROOT / "calibrated_comparison" / "summary.json"
    if summary.exists():
        sources.append({"id": "calibrated_comparison", "path": summary.relative_to(ROOT).as_posix(),
                        "data": json.loads(summary.read_text(encoding="utf-8-sig"))})
    return clean({"sources": sources})
