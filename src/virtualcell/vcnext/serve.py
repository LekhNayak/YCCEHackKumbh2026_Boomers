"""Build the paired-screen model as a `PredictorAdapter` for the inference registry.

Fitted on the registry's own `train` partition, scored index-wise against the loaded panel,
and refusing training/final rows exactly like every other model here -- `PredictorAdapter`
enforces that, not this module.

DEVIATION GAIN.  `predict()` rescales the deviation from the fitted mean by a per-line
constant and restores the on-target dip:

    x = mean + (pred - mean) * g        then        x[i, target_col[i]] = dip

The model is measurably UNDER-dispersed against ground truth (dispersion ratio 1.65 vs 3.69
on K562 at g = 1), so g > 1 moves it toward the truth.  The gain changes AMPLITUDE only --
direction and composition are untouched -- which is what separates it from the centering
coefficient, where pushing up makes the model a donor copy and MAE explodes.

The values were SELECTED on `val` under the full mandatory-baseline gate (val MAE <=
Perturbation-Mean and val DE-direction >= Perturbation-Mean) and then VALIDATED out of
sample on five split seeds' `dev` panels.  Only gains clearing PDS-L1, MAE *and* DE-direction
on 5/5 seeds are eligible.  K562 1.55 was selected on a single seed and REJECTED by
replication -- its MAE crosses the baseline on split seed 777 -- which is why K562 ships 1.4
and not 1.55.  The two lines bind on different constraints: K562 on MAE, RPE1 on
DE-direction.  Pass `gain=1.0` to recover the raw model.

MEMBERS are an ADDITIVE decomposition, not a mixture: `transfer_anchor` is the donor-only
prediction and `context_kernel` the recipient-only remainder, and they do NOT average to
`predict()`.  Their spread is a meaningful disagreement signal but must not be presented as
mixture variance.
"""
from __future__ import annotations

import numpy as np

from ..inference.adapters import PredictorAdapter
from ..services.datasets import FILES, load_dataset
from .model import KernelWeights, TransferGeometry
from .transfer import build_donor_prior

VERSION = "vcnext-1.1"
WEIGHTS = KernelWeights(response=0.8, donor=0.4, name=0.0, alpha=0.5, centering=1.25)
DONOR_OF = {"K562": "RPE1", "RPE1": "K562"}

#: Highest deviation gain clearing PDS-L1, MAE and DE-direction against Perturbation-Mean
#: on ALL FIVE split seeds' dev panels.
GAIN = {"K562": 1.4, "RPE1": 1.3}


def _load_donor(line: str, root):
    """Load the OTHER screen through the shared catalog, so the panel is built identically."""
    from pathlib import Path
    donor = DONOR_OF[line]
    path = Path(root) / "data" / FILES[donor]
    if not path.exists():
        raise FileNotFoundError(
            f"vcnext needs the paired screen for {donor} at {path}. Both Replogle archives "
            f"must be present -- this model reads the other cell line as its prior.")
    return load_dataset(donor, root)


def donor_prior_for(data, root, rank: int = 64):
    """The aligned donor prior for `data`. Independent of which recipient rows are visible.

    Stage 2 needs this separately: the simulation engine holds the archive, the live model
    factory deliberately does not, so the prior is built here and handed over as data.
    """
    return build_donor_prior(data, _load_donor(data.cell_line, root), rank=rank)


def apply_gain(pred, q, mean, cols, dip, g):
    """Scale the deviation from `mean` by `g`, then restore the on-target dip.

    Shared by the Stage 1 adapter and the Stage 2 live fit so the two cannot drift apart.
    At g == 1.0 this is the identity apart from the float32 cast.
    """
    if g == 1.0:
        return pred.astype(np.float32)
    x = mean + (pred - mean) * g
    ok = cols[q] >= 0
    x[np.flatnonzero(ok), cols[q][ok]] = dip
    return x.astype(np.float32)


def build_vcnext_model(data, root, *, splits, meta=None, rank: int = 32,
                       gain: float | None = None, fit_uncertainty: bool = True):
    """Return a fitted `PredictorAdapter` for `data` (already loaded by the caller).

    `data`   the recipient line, as the registry loaded it
    `root`   repository root, used only to find the donor archive
    `splits` the registry's own `make_target_splits` result -- not recomputed here, so the
             model is fitted on exactly the partition every other registered model uses
    """
    line = data.cell_line
    if line not in DONOR_OF:
        raise ValueError(f"vcnext has no paired screen for {line!r}")
    donor = _load_donor(line, root)
    prior = build_donor_prior(data, donor, rank=64)
    tr = np.asarray(splits["train_idx"], dtype=np.int64)
    geo = TransferGeometry(tr, data.delta[tr], data.target_col, data.target_symbol,
                           prior, rank=rank)
    g = float(GAIN[line] if gain is None else gain)
    floor_gene = data.control_delta.std(axis=0, ddof=1)

    def gained(pred, q):
        """`geo.predict` already writes the dip and scaling would drag it toward the mean."""
        return apply_gain(pred, q, geo.mean, data.target_col, geo.dip, g)

    def signals(q, pred):
        dist = 1.0 - (geo.response_profile[q] @ geo.response_profile[geo.obs].T).max(1)
        strength = prior.strength[q]
        have = prior.have[q].astype(np.float32)
        mag = np.abs(pred - geo.mean).mean(1)
        noise = (np.abs(pred - geo.mean) / np.maximum(floor_gene, 1e-6)).mean(1)
        anchor = (np.linalg.norm(geo.anchor[q], axis=1) if geo.anchor is not None
                  else np.zeros(len(q), np.float32))
        X = np.column_stack([dist, strength, have, mag, noise, anchor,
                             np.log1p(strength), dist * (1 - have)])
        return X, {"distance": dist, "donor_strength": strength,
                   "predicted_magnitude": mag, "noise_adjusted": noise,
                   "anchor_norm": anchor, "donor_covered": have}

    head = None
    if fit_uncertainty and len(splits.get("calib_idx", [])):
        # Fitted on `calib` -- reserved for post-hoc calibration -- against the prediction
        # actually SERVED, gain included: a sigma calibrated on the ungained error would
        # under-state the error of a model whose deviations are 1.3-1.4x larger.
        from sklearn.ensemble import GradientBoostingRegressor
        cal = np.asarray(splits["calib_idx"], dtype=np.int64)
        pc = gained(geo.predict(cal, WEIGHTS), cal)
        Xc, _ = signals(cal, pc)
        head = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                         random_state=0).fit(
            Xc, np.abs(pc - data.delta[cal]).mean(1))

    info = dict(meta or {})
    info.update(name=info.get("name", "vcnext"), version=VERSION, kind="vcnext",
                cell_line=line, fingerprint=data.fingerprint,
                n_features=int(len(data.gene_ensg)), n_train=int(len(tr)),
                uncertainty="calibrated estimated MAE" if head is not None else "unavailable",
                donor=DONOR_OF[line], donor_fingerprint=donor.fingerprint,
                targets_with_donor=int(prior.have.sum()),
                shared_panel_genes=int(prior.audit["shared_panel_genes"]),
                weights=dict(WEIGHTS.__dict__), split_seed=int(splits["split_seed"]),
                deviation_gain=g, deviation_gain_is_default=bool(gain is None),
                deviation_gain_validated_on="5/5 split seeds, dev panel, all three "
                                            "mandatory-baseline gates",
                members_are="additive decomposition, not a mixture")

    def predict(q):
        q = np.asarray(q, dtype=np.int64)
        return gained(geo.predict(q, WEIGHTS), q)

    def members(q):
        q = np.asarray(q, dtype=np.int64)
        c = geo.components(q, WEIGHTS)
        return {"transfer_anchor": gained(geo.mean + c["shared"], q),
                "context_kernel": gained(geo.mean + c["specific"], q)}

    def uncertainty(q):
        q = np.asarray(q, dtype=np.int64)
        pred = gained(geo.predict(q, WEIGHTS), q)
        X, sig = signals(q, pred)
        sig["gp_posterior_variance"] = geo.posterior_variance(q, WEIGHTS)
        comp = geo.components(q, WEIGHTS)
        total = comp["shared_norm"] + comp["specific_norm"]
        sig["shared_fraction"] = comp["shared_norm"] / np.maximum(total, 1e-9)
        sigma = (np.maximum(head.predict(X), 0.0).astype(np.float32)
                 if head is not None else None)
        return pred, sigma, sig

    return PredictorAdapter(info, splits, predict, members,
                            uncertainty if head is not None else None)
