"""MED-01 service: live oracle swap + a 10-round loop that actually runs on demand.

The live stage requires switching the hidden oracle to a freshly seeded blind split, or
from K562 to RPE1, and then plotting a full 10-round learning curve against the Random and
Linear baselines.  A read-only API that replays curves from disk cannot do that: there is
no run on disk for a split that did not exist until the judge asked for it.  So the loop
here is a job, not a file.

    POST /api/oracle   mint a blind split from a seed the caller chooses, and assert it is
                       leakage-free before returning its id
    POST /api/runs     start a 10-round loop against that oracle id (async)
    GET  /api/runs/ID  poll status, curves so far, and the per-round batch explanation

Both cell lines are loaded once at startup and stay resident -- loading is the expensive
part (~5 s and ~400 MB each), inference is milliseconds.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat                                        # noqa: E402
from vcnext.transfer import build_donor_prior                    # noqa: E402
from vcnext.model import TransferGeometry, KernelWeights          # noqa: E402
from vcnext.acquisition2 import POLICIES                          # noqa: E402
from vcnext.loop import run_loop, alc_auc                         # noqa: E402
from vcnext.evalx import null_floor_mask                          # noqa: E402
from vcnext.compat import vsplits, vmetrics, vbaselines            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)

STATE: dict = {"lines": {}, "priors": {}, "oracles": {}, "runs": {}}
LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in ("K562", "RPE1"):
        STATE["lines"][name] = compat.load(name)
    for rec, don in (("K562", "RPE1"), ("RPE1", "K562")):
        STATE["priors"][rec] = build_donor_prior(
            STATE["lines"][rec], STATE["lines"][don], rank=64)
    yield
    STATE["lines"].clear(); STATE["priors"].clear()


app = FastAPI(title="MED-01 Virtual Cell + Paired-Screen Oracle", lifespan=lifespan)


# --------------------------------------------------------------------------- schemas
class OracleRequest(BaseModel):
    cell_line: str = Field(..., pattern="^(K562|RPE1)$")
    split_seed: int = 20261218
    n_initial: int = 300


class RunRequest(BaseModel):
    oracle_id: str
    policies: list[str] = ["effect_weighted", "random"]
    rounds: int = 10
    batch: int = 20
    seeds: int = 1


# ------------------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    return {"status": "ok", "lines_loaded": sorted(STATE["lines"]),
            "policies": sorted(POLICIES), "weights": WEIGHTS.__dict__,
            "n_oracles": len(STATE["oracles"]), "n_runs": len(STATE["runs"])}


@app.get("/api/cell-lines")
def cell_lines():
    out = []
    for name, d in STATE["lines"].items():
        p = STATE["priors"][name]
        out.append({"cell_line": name, "fingerprint": d.fingerprint,
                    "n_targets": int(len(d.target_key)), "n_genes": int(len(d.gene_ensg)),
                    "n_controls": int(len(d.control_delta)),
                    "donor": p.donor, "donor_fingerprint": p.donor_fingerprint,
                    "targets_with_donor": p.audit["targets_with_donor"],
                    "shared_panel_genes": p.audit["shared_panel_genes"]})
    return out


@app.post("/api/oracle")
def mint_oracle(req: OracleRequest):
    """Mint a blind split from a caller-chosen seed. This is the live oracle swap."""
    d = STATE["lines"][req.cell_line]
    sp = vsplits.make_target_splits(d.target_key, split_seed=req.split_seed)
    vsplits.check_no_leakage(sp)                       # raises if any pair overlaps
    al = vsplits.make_active_learning_split(sp, n_initial=req.n_initial,
                                           split_seed=req.split_seed)
    pool = np.concatenate([al["initial_idx"], al["candidate_idx"]])
    overlap = int(len(np.intersect1d(pool, sp["dev_idx"])))
    if overlap:
        raise HTTPException(500, f"pool/dev overlap of {overlap} rows")
    fmask, floor = null_floor_mask(d.delta[sp["dev_idx"]], d.control_delta)
    oid = f"orc_{req.cell_line}_{req.split_seed}_{uuid.uuid4().hex[:6]}"
    with LOCK:
        STATE["oracles"][oid] = {
            "oracle_id": oid, "cell_line": req.cell_line, "split_seed": req.split_seed,
            "pool": pool, "initial": al["initial_idx"], "eval": sp["dev_idx"],
            "floor_mask": fmask,
            "meta": {
                "oracle_id": oid, "cell_line": req.cell_line,
                "split_seed": req.split_seed, "fingerprint": d.fingerprint,
                "donor": STATE["priors"][req.cell_line].donor,
                "n_pool": int(len(pool)), "n_initial": int(len(al["initial_idx"])),
                "n_candidates": int(len(al["candidate_idx"])),
                "n_eval": int(len(sp["dev_idx"])),
                "n_eval_measurable": int(fmask.sum()),
                "control_floor_l2": round(floor, 5),
                "leakage_check": "pass: partitions disjoint, pool disjoint from eval, "
                                 "final partition never read",
            },
        }
    return STATE["oracles"][oid]["meta"]


@app.get("/api/oracle/{oracle_id}")
def get_oracle(oracle_id: str):
    o = STATE["oracles"].get(oracle_id)
    if not o:
        raise HTTPException(404, "unknown oracle_id")
    return o["meta"]


def _baselines(o):
    """Mean and Ridge-Linear reference lines, fitted on the oracle's initial labels."""
    d = STATE["lines"][o["cell_line"]]
    ev, init = o["eval"], o["initial"]
    tcol = d.target_col
    true = d.delta[ev]
    mean = vbaselines.PerturbationMeanBaseline().fit(d.delta[init]) \
        .predict(len(ev), d.delta.shape[1])
    from virtualcell import features as vfeatures
    fs, feats = vfeatures.build_features(d.delta, tcol, init, d.gene_stats, 32)
    ridge = vbaselines.RidgeLinearBaseline().fit(feats[init], d.delta[init]) \
        .predict(feats[ev])
    out = {}
    for nm, p in (("mean", mean), ("ridge_linear", ridge)):
        out[nm] = {
            "pds_l1": vmetrics.perturbation_discrimination_score(
                p, true, tcol[ev], "l1", exclusion="panel")["pds"],
            "mae": vmetrics.mae(p, true),
        }
    return out


def _worker(run_id):
    r = STATE["runs"][run_id]
    o = STATE["oracles"][r["oracle_id"]]
    d = STATE["lines"][o["cell_line"]]
    prior = STATE["priors"][o["cell_line"]]
    try:
        r["baselines"] = _baselines(o)
        total = len(r["jobs"])
        for n, (pol, seed) in enumerate(r["jobs"]):
            r["status"] = f"running {pol} (seed {seed}) — {n + 1}/{total}"

            def prog(p, s, rnd, point, _pol=pol, _s=seed):
                r["progress"] = {"policy": _pol, "seed": _s, "round": rnd}
                r["live"] = {"policy": _pol, "seed": _s, "point": point}

            res = run_loop(d, prior, o["pool"], o["initial"], o["eval"], pol,
                           rounds=r["rounds"], batch=r["batch"], acq_seed=seed,
                           weights=WEIGHTS, eval_floor_mask=o["floor_mask"],
                           progress=prog)
            r["results"].append(res)
        r["status"] = "done"
    except Exception as exc:                       # surface, never swallow
        r["status"] = f"error: {type(exc).__name__}: {exc}"
    r["finished_at"] = time.time()


@app.post("/api/runs")
def start_run(req: RunRequest):
    o = STATE["oracles"].get(req.oracle_id)
    if not o:
        raise HTTPException(404, "unknown oracle_id — mint one with POST /api/oracle")
    bad = [p for p in req.policies if p not in POLICIES]
    if bad:
        raise HTTPException(422, f"unknown policies {bad}; available {sorted(POLICIES)}")
    jobs = []
    for p in req.policies:
        n = req.seeds if p in ("random", "effect_weighted") else 1
        jobs += [(p, s) for s in range(n)]
    rid = f"run_{uuid.uuid4().hex[:8]}"
    with LOCK:
        STATE["runs"][rid] = {
            "run_id": rid, "oracle_id": req.oracle_id, "oracle": o["meta"],
            "jobs": jobs, "rounds": req.rounds, "batch": req.batch,
            "status": "queued", "results": [], "baselines": None,
            "progress": None, "live": None, "started_at": time.time(),
        }
    threading.Thread(target=_worker, args=(rid,), daemon=True).start()
    return {"run_id": rid, "n_jobs": len(jobs),
            "estimated_seconds": len(jobs) * (req.rounds + 1) * 5}


@app.get("/api/benchmark")
def benchmark():
    """The pre-computed 3-start x 5-seed benchmark, so the dashboard has something to
    show before a live run finishes.  Served straight from disk, labelled as offline --
    it is NOT produced by this process and must never be confused with a live curve."""
    import json
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = {"source": "outputs/stage2/summary.json", "kind": "offline_benchmark",
           "protocol": "3 starting subsets x 5 Uniform-Random seeds, 10 rounds x 20",
           "lines": {}}
    try:
        with open(os.path.join(root, "outputs", "stage2", "summary.json")) as fh:
            summ = json.load(fh)
    except FileNotFoundError:
        raise HTTPException(503, "benchmark not computed yet; run scripts/06_summarise_stage2.py")
    for line, blk in summ.items():
        rows = []
        for name, v in blk.get("cross_start", {}).items():
            rows.append({"policy": name,
                         "mean_delta": v["mean_delta"],
                         "sd_across_starts": v["sd_delta_across_starts"],
                         "starts_clearing_band": v["starts_clearing_random_band"],
                         "n_starts": v["n_starts"],
                         "mean_delta_measurable": v["mean_delta_measurable"],
                         "batch_measurable_frac": v["mean_batch_measurable_frac"]})
        rows.sort(key=lambda r: -r["mean_delta"])
        out["lines"][line] = {
            "n_dev": blk.get("n_dev"), "dev_measurable": blk.get("dev_measurable"),
            "random_batch_measurable_frac": blk.get("random_batch_measurable_frac"),
            "policies": rows,
        }
    try:
        with open(os.path.join(root, "outputs", "donorfree_control.json")) as fh:
            out["donor_free_control"] = json.load(fh).get("verdict")
    except FileNotFoundError:
        pass
    return out


@app.get("/api/runs")
def list_runs():
    return [{"run_id": k, "status": v["status"], "oracle_id": v["oracle_id"],
             "cell_line": v["oracle"]["cell_line"], "split_seed": v["oracle"]["split_seed"],
             "n_done": len(v["results"]), "n_jobs": len(v["jobs"])}
            for k, v in sorted(STATE["runs"].items(),
                               key=lambda kv: -kv[1]["started_at"])]


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    r = STATE["runs"].get(run_id)
    if not r:
        raise HTTPException(404, "unknown run_id")
    rand = [x for x in r["results"] if x["policy"] == "random"]
    band = None
    if len(rand) >= 2:
        v = np.array([x["alc_auc_pds_l1"] for x in rand])
        band = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "n_seeds": len(v)}
    elif len(rand) == 1:
        band = {"mean": float(rand[0]["alc_auc_pds_l1"]), "sd": None, "n_seeds": 1}
    curves = [{"policy": x["policy"], "seed": x["acq_seed"],
               "curve": x["curve"], "batches": x["batches"],
               "alc_auc_pds_l1": x["alc_auc_pds_l1"],
               "alc_auc_pds_l1_measurable": x["alc_auc_pds_l1_measurable"],
               "mean_batch_measurable_frac": x["mean_batch_measurable_frac"],
               "delta_vs_random": (None if band is None else
                                   round(x["alc_auc_pds_l1"] - band["mean"], 5)),
               "oracle_audit": x["oracle_audit"]}
              for x in r["results"]]
    return {"run_id": run_id, "status": r["status"], "oracle": r["oracle"],
            "rounds": r["rounds"], "batch": r["batch"], "jobs": r["jobs"],
            "progress": r["progress"], "live": r["live"],
            "baselines": r["baselines"], "random_band": band, "curves": curves}


@app.get("/api/triage/{oracle_id}")
def triage(oracle_id: str, limit: int = 40):
    """Per-target triage view: predicted shift, shared vs context-specific split, and a
    coarse reliability band. Never a gate -- a hint, labelled as an error estimate."""
    o = STATE["oracles"].get(oracle_id)
    if not o:
        raise HTTPException(404, "unknown oracle_id")
    d = STATE["lines"][o["cell_line"]]
    prior = STATE["priors"][o["cell_line"]]
    geo = TransferGeometry(o["initial"], d.delta[o["initial"]], d.target_col,
                           d.target_symbol, prior, rank=32)
    ev = o["eval"]
    comp = geo.components(ev, WEIGHTS)
    var = geo.posterior_variance(ev, WEIGHTS)
    pred = comp["pred"]
    mag = np.abs(pred - geo.mean).mean(1)
    cuts = np.quantile(mag, [1 / 3, 2 / 3])
    # Two bands, because the analysis says they are different questions and point the
    # opposite way. Expected ABSOLUTE error rises with predicted magnitude -- a loud
    # perturbation has a big error because it has a big response. But error PER UNIT of
    # response falls with magnitude (rho_normalised is negative for every magnitude-like
    # signal), so a loud hit is in fact the one whose SHAPE is best predicted. Banding the
    # shortlist by magnitude alone would therefore tell a biologist to distrust exactly the
    # rows worth following up. Shape trust is banded on the epistemic signal instead:
    # GP posterior variance, with a transfer orphan forced to the bottom band.
    shape = var / max(float(np.max(var)), 1e-9)
    shape = np.where(prior.have[ev], shape, 1.0)
    scuts = np.quantile(shape, [1 / 3, 2 / 3])
    tot = comp["shared_norm"] + comp["specific_norm"] + 1e-9
    order = np.argsort(-mag)[:limit]
    rows = []
    for i in order:
        top = np.argsort(-np.abs(pred[i] - geo.mean))[:8]
        rows.append({
            "symbol": str(d.target_symbol[ev[i]]),
            "ensembl": str(d.target_ensg[ev[i]]),
            "predicted_magnitude": round(float(mag[i]), 5),
            "shared_fraction": round(float(comp["shared_norm"][i] / tot[i]), 3),
            "has_donor_screen": bool(prior.have[ev[i]]),
            "donor_strength": round(float(prior.strength[ev[i]]), 3),
            "posterior_variance": round(float(var[i]), 6),
            "expected_abs_error_band": ["low", "medium", "high"][
                int(np.digitize(mag[i], cuts))],
            "shape_reliability_band": ["high", "medium", "low"][
                int(np.digitize(shape[i], scuts))],
            "top_genes": [{"gene": str(d.gene_symbol[j]),
                           "delta": round(float(pred[i, j]), 4)} for j in top],
        })
    return {"oracle_id": oracle_id, "cell_line": o["cell_line"],
            "n_returned": len(rows),
            "caveat": "expected_abs_error_band is an absolute-error hint that includes "
                      "measurement noise and tracks response size, not trustworthiness. "
                      "shape_reliability_band is the epistemic one: it says how far this "
                      "target sits from the labelled set and whether the paired screen "
                      "covers it. Both are three coarse bands and neither may gate a "
                      "decision.",
            "targets": rows}


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))
