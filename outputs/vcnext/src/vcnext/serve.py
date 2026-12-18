"""Plug the paired-screen model into the peer project's inference engine.

The engine (`virtualcell.inference`) exposes `PredictorAdapter` as its public wrapper for
"any fitted model", and `ModelRegistry` dispatches on a hard-coded `kind`.  Adding a kind
would mean editing the peer repository, which this project does not do.  `PredictorAdapter`
is the documented interface and takes a plain `predict` closure, so this module builds one
directly.  Nothing in the peer tree is written to or modified.

What the adapter guarantees, inherited from the engine and asserted in
`scripts/12_inference_adapter.py`:

  * index-based scoring -- row positions into a loaded panel, never a free-text gene
  * training and `final` rows are REFUSED (`_blocked`), so the engine enforces the same
    leakage rule this project enforces for itself
  * output is validated `(len(idx), n_features)` float32 and finite
  * the dataset fingerprint is checked before anything is served

Three capabilities this model supplies that the registry's baselines do not:

  predict_members          -> the additive decomposition {transfer_anchor, context_kernel}
  predict_with_uncertainty -> sigma is a CALIBRATED estimated MAE fitted on `calib`
  signals                  -> includes genuine GP posterior variance, which is the only
                              epistemic signal here that is not effect-size re-discovery

NOTE on members.  For the registry's ensembles the members are a mixture and average to the
combined prediction.  Here they are an ADDITIVE decomposition: `transfer_anchor` is the
donor-only prediction and `context_kernel` is the recipient-only remainder, and they do not
average to `predict()`.  Their spread is still a meaningful disagreement signal, but a
client must not present it as mixture variance.

DEVIATION GAIN.  `predict()` rescales the deviation from the fitted mean by a per-line
constant and then restores the on-target dip:

    x = mean + (pred - mean) * g            then      x[i, target_col[i]] = dip

The model is measurably UNDER-dispersed against ground truth (dispersion ratio 1.65 vs
3.69 on K562 at g=1), so g > 1 moves it toward the truth.  The gain changes AMPLITUDE only:
direction and composition are untouched, which is what separates it from the centering
coefficient (that one changes how much of the prediction is the donor anchor, so pushing it
up makes the model a donor copy and MAE explodes).

The values are SELECTED on `val` under the full mandatory-baseline gate and then VALIDATED
out of sample on five split seeds' `dev` panels -- see `scripts/15_gain_selection.py` and
`scripts/16_gain_replication.py`.  Only gains clearing PDS-L1, MAE *and* DE-direction
against Perturbation-Mean on 5/5 seeds are eligible.  K562 1.55 was selected on the single
seed and REJECTED by replication (its MAE crosses the baseline on seed 777), which is why
K562 is 1.4 and not 1.55.  The two lines bind on different constraints: K562 on MAE, RPE1
on DE-direction.

Pass `gain=1.0` to recover the raw model -- the sweep scripts do, so they do not apply a
gain on top of one.
"""
from __future__ import annotations

import numpy as np

from . import compat
from .compat import vsplits
from .transfer import build_donor_prior
from .model import TransferGeometry, KernelWeights

VERSION = "vcnext-1.1"
WEIGHTS = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)
SPLIT_SEED = 20261218
DONOR_OF = {"K562": "RPE1", "RPE1": "K562"}

#: Highest deviation gain clearing PDS-L1, MAE and DE-direction against Perturbation-Mean
#: on ALL FIVE split seeds' dev panels (`outputs/gain_replication.json`).
GAIN = {"K562": 1.4, "RPE1": 1.3}


def build_vcnext_model(line: str, *, split_seed: int = SPLIT_SEED, rank: int = 32,
                       fit_uncertainty: bool = True, gain: float | None = None):
    """Return (PredictorAdapter, context) for `line`, donor-informed and frozen.

    `context` carries the objects a service needs for display (gene ids, symbols, the
    split) so a caller never has to reach back into the loaders itself.
    """
    from virtualcell.inference import PredictorAdapter      # peer package, read-only

    if line not in DONOR_OF:
        raise ValueError(f"unknown cell line {line!r}")
    rec = compat.load(line)
    don = compat.load(DONOR_OF[line])
    prior = build_donor_prior(rec, don, rank=64)
    sp = vsplits.make_target_splits(rec.target_key, split_seed=split_seed)
    tr = sp["train_idx"]
    geo = TransferGeometry(tr, rec.delta[tr], rec.target_col, rec.target_symbol,
                           prior, rank=rank)
    floor_gene = rec.control_delta.std(axis=0, ddof=1)
    g = float(GAIN[line] if gain is None else gain)

    def _gained(pred, q):
        """Scale the deviation from the fitted mean, then restore the on-target dip.

        `geo.predict` already writes the dip, and scaling would drag it toward the mean, so
        it is rewritten here rather than left to the caller.  At g == 1.0 this is the
        identity apart from the float32 cast, so the raw model is exactly recoverable.
        """
        if g == 1.0:
            return pred.astype(np.float32)
        x = geo.mean + (pred - geo.mean) * g
        good = geo.cols[q] >= 0
        x[good, geo.cols[q][good]] = geo.dip
        return x.astype(np.float32)

    def _signals(q, pred):
        dist = 1.0 - (geo.response_profile[q] @ geo.response_profile[geo.obs].T).max(1)
        donor_s = prior.strength[q]
        have = prior.have[q].astype(np.float32)
        mag = np.abs(pred - geo.mean).mean(1)
        noise = (np.abs(pred - geo.mean) / np.maximum(floor_gene, 1e-6)).mean(1)
        anchor_n = (np.linalg.norm(geo.anchor[q], axis=1) if geo.anchor is not None
                    else np.zeros(len(q), np.float32))
        X = np.column_stack([dist, donor_s, have, mag, noise, anchor_n,
                             np.log1p(donor_s), dist * (1 - have)])
        return X, {"distance": dist, "donor_strength": donor_s,
                   "predicted_magnitude": mag, "noise_adjusted": noise,
                   "anchor_norm": anchor_n, "donor_covered": have}

    head = None
    if fit_uncertainty:
        # Fitted on `calib` -- the partition reserved for exactly this and nothing else.
        from sklearn.ensemble import GradientBoostingRegressor
        cal = np.asarray(sp["calib_idx"], dtype=np.int64)
        # Fit on the prediction the adapter actually SERVES, gain included: a sigma
        # calibrated against the ungained error would under-state the error of a model
        # whose deviations are 1.3-1.4x larger.
        pc = _gained(geo.predict(cal, WEIGHTS), cal)
        Xc, _ = _signals(cal, pc)
        ec = np.abs(pc - rec.delta[cal]).mean(1)
        head = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                         learning_rate=0.05, random_state=0).fit(Xc, ec)

    meta = {
        "name": "vcnext_paired_screen", "version": VERSION, "kind": "vcnext",
        "cell_line": line, "fingerprint": rec.fingerprint,
        "n_features": int(len(rec.gene_ensg)), "n_train": int(len(tr)),
        "uncertainty": "calibrated estimated MAE" if head is not None else "unavailable",
        "donor": DONOR_OF[line], "donor_fingerprint": don.fingerprint,
        "targets_with_donor": int(prior.have.sum()),
        "shared_panel_genes": int(prior.audit["shared_panel_genes"]),
        "weights": dict(WEIGHTS.__dict__), "split_seed": int(split_seed),
        "members_are": "additive decomposition, not a mixture",
        "deviation_gain": g,
        "deviation_gain_is_default": bool(gain is None),
        "deviation_gain_validated_on": "5/5 split seeds, dev panel, all three "
                                       "mandatory-baseline gates",
    }

    def predict(q):
        q = np.asarray(q, dtype=np.int64)
        return _gained(geo.predict(q, WEIGHTS), q)

    def members(q):
        # Gained on the same scale as `predict` so a client plotting a member beside the
        # prediction is not comparing two different amplitudes.  Still additive, still not
        # a mixture -- the gain does not change that.
        q = np.asarray(q, dtype=np.int64)
        c = geo.components(q, WEIGHTS)
        return {"transfer_anchor": _gained(geo.mean + c["shared"], q),
                "context_kernel": _gained(geo.mean + c["specific"], q)}

    def uncertainty(q):
        q = np.asarray(q, dtype=np.int64)
        pred = _gained(geo.predict(q, WEIGHTS), q)
        X, sig = _signals(q, pred)
        sig["gp_posterior_variance"] = geo.posterior_variance(q, WEIGHTS)
        comp = geo.components(q, WEIGHTS)
        tot = comp["shared_norm"] + comp["specific_norm"]
        sig["shared_fraction"] = (comp["shared_norm"] / np.maximum(tot, 1e-9))
        sigma = (np.maximum(head.predict(X), 0.0).astype(np.float32)
                 if head is not None else None)
        return pred, sigma, sig

    adapter = PredictorAdapter(meta, sp, predict, members,
                               uncertainty if head is not None else None)
    ctx = {"data": rec, "donor": don, "prior": prior, "geometry": geo, "splits": sp,
           "gene_ensg": rec.gene_ensg, "gene_symbol": rec.gene_symbol,
           "target_symbol": rec.target_symbol, "target_key": rec.target_key}
    return adapter, ctx
