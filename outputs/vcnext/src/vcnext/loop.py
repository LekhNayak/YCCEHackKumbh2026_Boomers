"""The 10-round Virtual Wet-Lab Oracle loop.

Leakage discipline, stated so it can be checked rather than trusted:

* The acquisition pool is drawn from `train` ONLY.  `val` chose the Stage 1 configuration
  and nothing else; `calib`, `dev` and `final` never enter the pool.  The peer project
  found and fixed a leak where validation targets sat in the pool while also driving
  checkpoint selection, which reversed its earlier conclusion -- this runner reproduces
  the corrected arrangement.
* The curve is scored on `dev`, which is disjoint from the pool, and the same `dev`
  panel is used for every policy and every seed within a cell line.
* The oracle reveals a label only for a row the policy asked for, and the runner asserts
  that each batch is new, in-pool, and the right size before revealing anything.
* `final` is never read.

Scoring.  PDS (L1 and cosine) and MAE on `dev` after every round, giving 11 points per
curve, with rounds 1-10 integrated by the trapezoid rule for ALC-AUC.  Round 0 is the
common start and is excluded from the integral, so the area measures what the acquisitions
bought rather than where they began.
"""
from __future__ import annotations

import numpy as np

from .acquisition2 import Context, POLICIES
from .model import TransferGeometry, KernelWeights
from .compat import vmetrics


def alc_auc(values) -> float:
    """Trapezoid area over rounds 1..R, normalised to a per-round average."""
    v = np.asarray(values, dtype=np.float64)[1:]
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan")
    return float(np.trapezoid(v, dx=1.0) / (len(v) - 1))


class Oracle:
    """Holds the labels. The only way to see one is to ask for the row."""

    def __init__(self, delta, pool, seed):
        self._delta = delta
        self._pool = set(int(i) for i in pool)
        self.revealed: list[int] = []
        self.seed = seed
        self.audit = {"requests": 0, "rows_revealed": 0, "violations": []}

    def reveal(self, idx, batch):
        idx = np.asarray(idx, dtype=np.int64)
        self.audit["requests"] += 1
        if len(idx) != batch:
            self.audit["violations"].append(f"batch size {len(idx)} != {batch}")
        if len(np.unique(idx)) != len(idx):
            self.audit["violations"].append("duplicate rows within one batch")
        if any(int(i) not in self._pool for i in idx):
            self.audit["violations"].append("row requested from outside the pool")
        if set(int(i) for i in idx) & set(self.revealed):
            self.audit["violations"].append("row already revealed")
        if self.audit["violations"]:
            raise AssertionError("oracle contract violated: "
                                 + "; ".join(self.audit["violations"]))
        self.revealed.extend(int(i) for i in idx)
        self.audit["rows_revealed"] = len(self.revealed)
        return self._delta[idx]


def run_loop(rec, prior, pool, initial, eval_idx, policy_name, *, rounds=10, batch=20,
             acq_seed=0, weights=None, rank=32, eval_floor_mask=None, progress=None):
    """One policy, one start, one acquisition seed. Returns the curve and per-round log."""
    weights = weights or KernelWeights(0.8, 0.4, 0.0, 0.5, 1.25)
    rng = np.random.default_rng(acq_seed)
    tcol, tsym = rec.target_col, rec.target_symbol
    true_eval = rec.delta[eval_idx]
    tc_eval = tcol[eval_idx]
    floor_gene = rec.control_delta.std(axis=0, ddof=1)
    eff_floor = float(np.percentile(np.linalg.norm(rec.control_delta, axis=1), 95))

    labelled = np.array(sorted(int(i) for i in initial), dtype=np.int64)
    oracle = Oracle(rec.delta, np.setdiff1d(pool, labelled), acq_seed)
    policy = POLICIES[policy_name]

    curve, log = [], []
    for rnd in range(rounds + 1):
        geo = TransferGeometry(labelled, rec.delta[labelled], tcol, tsym, prior, rank=rank)
        pred = geo.predict(eval_idx, weights)
        point = {
            "round": rnd, "n_labelled": int(len(labelled)),
            "pds_l1": vmetrics.perturbation_discrimination_score(
                pred, true_eval, tc_eval, "l1", exclusion="panel")["pds"],
            "pds_cosine": vmetrics.perturbation_discrimination_score(
                pred, true_eval, tc_eval, "cosine", exclusion="panel")["pds"],
            "mae": vmetrics.mae(pred, true_eval),
        }
        if eval_floor_mask is not None and eval_floor_mask.sum() >= 10:
            m = eval_floor_mask
            point["pds_l1_measurable"] = vmetrics.perturbation_discrimination_score(
                pred[m], true_eval[m], tc_eval[m], "l1", exclusion="panel")["pds"]
        curve.append(point)
        if progress:
            progress(policy_name, acq_seed, rnd, point)
        if rnd == rounds:
            break

        candidates = np.setdiff1d(pool, labelled)
        if len(candidates) < batch:
            raise RuntimeError("pool exhausted before the last round")

        # Features and an advisory error estimate, both computed without any pool label.
        feats = geo.features()
        qpred = geo.predict(candidates, weights)
        # Two separate signals, kept separate on purpose. `unc` is the kernel ridge's GP
        # posterior variance -- genuinely epistemic, and carrying no effect-size
        # information. `mag` is predicted effect magnitude relative to the per-gene noise
        # floor. Feeding `mag` to a policy named `uncertainty` would turn the headline
        # comparison into a tautology, so they are given to different policies.
        unc = geo.posterior_variance(candidates, weights)
        mag = (np.abs(qpred - geo.mean) / np.maximum(floor_gene, 1e-6)).mean(1)

        rev_eff = np.linalg.norm(rec.delta[labelled], axis=1) > eff_floor
        ctx = Context(
            candidates=candidates, labelled=labelled, batch=batch, rng=rng,
            feats=feats, uncertainty=unc, magnitude=mag,
            donor_profile=None if prior is None else prior.profile,
            donor_strength=None if prior is None else prior.strength,
            donor_have=None if prior is None else prior.have,
            revealed_measurable=rev_eff,
        )
        picked = np.asarray(policy(ctx), dtype=np.int64)
        oracle.reveal(picked, batch)
        labelled = np.array(sorted(labelled.tolist() + picked.tolist()), dtype=np.int64)
        log.append({
            "round": rnd + 1,
            "symbols": tsym[picked].tolist(),
            "batch_measurable_frac": round(float(
                (np.linalg.norm(rec.delta[picked], axis=1) > eff_floor).mean()), 4),
            "batch_mean_donor_strength": (None if prior is None else
                                          round(float(prior.strength[picked].mean()), 4)),
            "pool_mean_donor_strength": (None if prior is None else
                                         round(float(prior.strength[candidates].mean()), 4)),
            "batch_mean_uncertainty": round(float(
                unc[np.searchsorted(candidates, picked)].mean()), 6),
            "pool_mean_uncertainty": round(float(unc.mean()), 6),
            "batch_mean_magnitude": round(float(
                mag[np.searchsorted(candidates, picked)].mean()), 5),
            "pool_mean_magnitude": round(float(mag.mean()), 5),
        })

    return {
        "policy": policy_name, "acq_seed": acq_seed,
        "curve": curve, "batches": log,
        "alc_auc_pds_l1": alc_auc([c["pds_l1"] for c in curve]),
        "alc_auc_pds_cosine": alc_auc([c["pds_cosine"] for c in curve]),
        "alc_auc_neg_mae": alc_auc([-c["mae"] for c in curve]),
        "alc_auc_pds_l1_measurable": (
            alc_auc([c["pds_l1_measurable"] for c in curve])
            if "pds_l1_measurable" in curve[0] else None),
        "oracle_audit": oracle.audit,
        "mean_batch_measurable_frac": round(float(
            np.mean([b["batch_measurable_frac"] for b in log])), 4) if log else None,
    }
