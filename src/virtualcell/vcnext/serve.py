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

#: Per-readout-gene dispersion reallocation layered on the constant gain. The constant moves
#: every gene by the same factor, but the per-gene sd ratio against truth has a median of
#: 2.60 (K562) / 2.45 (RPE1) with a wide spread, so one number is the wrong shape. `lam`
#: shrinks each gene's matched ratio back toward the constant; `lam -> inf` IS the constant,
#: which is why the constant is exactly recoverable. Chosen under the same rule as the gain
#: and then tightened: clear all three mandatory gates on 5/5 dev panels AND beat the
#: constant on BOTH PDS variants on 5/5. Worth +0.00662 / +0.00230 PDS-L1 and +27.6 / +16.1
#: DEG calls over the constant.
REALLOC = {"K562": {"arm": "gene_var", "lam": 10.0},
           "RPE1": {"arm": "gene_var", "lam": 30.0}}
REALLOC_CLIP = (0.1, 8.0)


#: Benjamini-Hochberg level for the significance table. Left at the conventional value on
#: purpose: the call count is fixed by calibrating the z-scale (below), not by moving this.
DE_ALPHA = 0.05


def bh_mask(z, alpha=DE_ALPHA):
    """Per-row Benjamini-Hochberg on a two-sided Gaussian control null."""
    from scipy.special import ndtri
    n = z.shape[1]
    thresholds = -ndtri(0.5 * alpha * np.arange(1, n + 1) / n)
    ordered = np.sort(z, axis=1)[:, ::-1]
    passes = ordered >= thresholds
    last = n - 1 - passes[:, ::-1].argmax(1)
    cutoff = np.where(passes.any(1), ordered[np.arange(len(z)), last], np.inf)
    return z >= cutoff[:, None]


def fit_z_scale(pred_cal, real_cal, centre, sd, alpha=DE_ALPHA, lo=1.0, hi=8.0, iters=40):
    """One scalar putting predicted z-scores on the same scale as observed ones.

    `cell_eval2` thresholds the `p_adj` column of the DE table WE submit at 0.05 and never
    runs a test on the predicted matrix, so the predicted DEG count is a property of the
    significance we report. Three of its six scored `vcc2026` members are bounded by that
    count, and at face value we call roughly half as many genes as the data does.

    The reason is not disagreement about which genes moved, it is that the prediction is a
    smoother and is under-dispersed as a whole (ratio 2.47 vs a truth of 3.69 on K562), so
    every z-score is shrunk by about the same factor and a fixed alpha then cuts too deep.
    Correcting that factor is a calibration; loosening alpha to get the same call count
    would instead mean reporting significance the stated null does not support.

    `c` is the factor making the predicted call count match the observed one on `calib`,
    found by bisection -- the count is monotone in `c`. Fitted on `calib` only; `dev` and
    `final` are never read. It is ONE number per line, applied to every row identically, so
    by the per-gene/per-target distinction in `docs/VCNEXT_PAIRED_SCREEN.md` it cannot
    disturb a rank metric; and it touches only the significance table, so PDS and MAE are
    unchanged by construction.
    """
    zp = np.abs((pred_cal - centre) / sd)
    target = float(bh_mask(np.abs((real_cal - centre) / sd), alpha).sum(1).mean())
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float(bh_mask(zp * mid, alpha).sum(1).mean()) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gene_gain(geo, data, calib_idx, g0, lam, clip=REALLOC_CLIP):
    """Per-gene amplitude: each readout gene's own dispersion ratio, shrunk toward `g0`.

    Variance matching, not least squares. Regression would pick the MSE-optimal amplitude,
    which Cauchy-Schwarz puts at or below the norm-matching value -- measured, and it loses
    PDS, calls and overlap on both lines (`outputs/magnitude_head.json`). Matching the second
    moment is the point: the model is under-dispersed and the metric rewards dispersion.

    Each target's OWN transcript is masked out of both moments, because the on-target dip is
    written separately and would otherwise dominate its column.

    Fitted on `calib`, the partition reserved for post-hoc calibration. Note that the
    uncertainty head is also fitted there, on predictions that already carry this vector, so
    sigma inherits a little in-sample optimism from it; both are post-hoc uses of the same
    reserved rows and neither touches `dev` or `final`.
    """
    q = np.asarray(calib_idx, dtype=np.int64)
    v = (geo.predict(q, WEIGHTS) - geo.mean).astype(np.float64)
    y = (data.delta[q] - geo.mean).astype(np.float64)
    m = np.ones_like(v)
    ok = data.target_col[q] >= 0
    m[np.flatnonzero(ok), data.target_col[q][ok]] = 0.0
    n = np.maximum(m.sum(0), 1.0)
    vv = (m * v * v).sum(0) / n
    yy = (m * y * y).sum(0) / n
    ratio = np.where(vv > 1e-12, np.sqrt(yy / np.maximum(vv, 1e-12)), g0)
    a = (np.clip(ratio, *clip) + lam * g0) / (1.0 + lam)
    return np.clip(a, *clip).astype(np.float32)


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

    `g` is a scalar (the constant gain) or one value per readout gene (the reallocation).
    Shared by the Stage 1 adapter and the Stage 2 live fit so the two cannot drift apart.
    At a scalar g == 1.0 this is the identity apart from the float32 cast.
    """
    g = np.asarray(g, dtype=np.float32)
    if g.ndim == 0 and float(g) == 1.0:
        return pred.astype(np.float32)
    x = mean + (pred - mean) * g
    ok = cols[q] >= 0
    x[np.flatnonzero(ok), cols[q][ok]] = dip
    return x.astype(np.float32)


def build_vcnext_model(data, root, *, splits, meta=None, rank: int = 32,
                       gain: float | None = None, reallocate: bool | None = None,
                       fit_uncertainty: bool = True):
    """Return a fitted `PredictorAdapter` for `data` (already loaded by the caller).

    `data`        the recipient line, as the registry loaded it
    `root`        repository root, used only to find the donor archive
    `splits`      the registry's own `make_target_splits` result -- not recomputed here, so
                  the model is fitted on exactly the partition every other registered model
                  uses
    `gain`        override the per-line constant gain; `1.0` recovers the raw model
    `reallocate`  apply the per-gene reallocation. Defaults to "only on the shipped path",
                  i.e. when `gain` is not overridden -- so a caller sweeping the gain from
                  raw gets exactly the amplitude it asked for and nothing layered on top.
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

    # The reallocation vector is shrunk toward `g` and REPLACES it; it is not multiplied in.
    cal = np.asarray(splits.get("calib_idx", ()), dtype=np.int64)
    spec = REALLOC.get(line)
    use_realloc = (gain is None) if reallocate is None else bool(reallocate)
    amplitude = g
    if use_realloc and spec is not None and len(cal):
        amplitude = gene_gain(geo, data, cal, g, spec["lam"])

    def gained(pred, q):
        """`geo.predict` already writes the dip and scaling would drag it toward the mean."""
        return apply_gain(pred, q, geo.mean, data.target_col, geo.dip, amplitude)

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

    # Significance scale, fitted on calib and frozen. Affects only the DE table.
    centre_g = data.control_delta.mean(0)
    sd_g = np.where(floor_gene > 1e-8, floor_gene, np.median(floor_gene[floor_gene > 1e-8]))
    z_scale = 1.0
    if len(cal):
        z_scale = float(fit_z_scale(
            apply_gain(geo.predict(cal, WEIGHTS), cal, geo.mean, data.target_col,
                       geo.dip, amplitude),
            data.delta[cal], centre_g, sd_g))

    def significance(pred):
        """Calibrated z and the BH mask for a predicted delta block, as submitted."""
        z = np.abs((np.asarray(pred, dtype=np.float64) - centre_g) / sd_g) * z_scale
        return z, bh_mask(z)

    head = None
    if fit_uncertainty and len(splits.get("calib_idx", [])):
        # Fitted on `calib` -- reserved for post-hoc calibration -- against the prediction
        # actually SERVED, gain included: a sigma calibrated on the ungained error would
        # under-state the error of a model whose deviations are 1.3-1.4x larger.
        from sklearn.ensemble import GradientBoostingRegressor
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
                gene_reallocation=(None if not isinstance(amplitude, np.ndarray) else {
                    "arm": spec["arm"], "lam": spec["lam"],
                    "fitted_on": "calib",
                    "gene_gain_median": round(float(np.median(amplitude)), 4),
                    "gene_gain_range": [round(float(amplitude.min()), 4),
                                        round(float(amplitude.max()), 4)],
                    "selected_by": "5/5 dev panels on all three mandatory gates and on both "
                                   "PDS variants against the constant gain"}),
                deviation_gain_validated_on="5/5 split seeds, dev panel, all three "
                                            "mandatory-baseline gates",
                significance_z_scale=round(z_scale, 4),
                significance_rule=f"two-sided Gaussian control null, per-row "
                                  f"Benjamini-Hochberg at alpha={DE_ALPHA}, z scaled by "
                                  f"{z_scale:.4f} fitted on calib to match the observed "
                                  f"call count",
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

    adapter = PredictorAdapter(info, splits, predict, members,
                               uncertainty if head is not None else None)
    # Not part of the PredictorAdapter contract, so attached rather than wrapped: a caller
    # building the submission DE table needs it, a caller scoring the matrix does not.
    adapter.significance = significance
    return adapter
