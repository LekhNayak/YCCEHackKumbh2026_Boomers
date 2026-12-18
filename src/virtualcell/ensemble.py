"""Deep ensembles, prediction blending and per-target uncertainty.

Covers Phase 1.5 item 4 (weighted blend of the PDS-selected and loss-selected predictors)
and Phase 2 items 7-9 (three-member ensemble, per-target uncertainty, calibration).

All ensemble members share the *same* training targets and differ only in `model_seed`,
which is what makes the spread epistemic rather than a split artefact. Phase 1 could not do
this cleanly because one `--seed` drove both; splits.py now separates them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .metrics import perturbation_discrimination_score
from .train import TrainConfig, train_model


@dataclass
class EnsembleResult:
    members: list
    member_metas: list[dict]
    model_seeds: list[int]

    def predict(self, feats, target_col, device="cpu") -> np.ndarray:
        """(n_members, n_targets, n_genes) stacked member predictions."""
        return np.stack([m.predict_numpy(feats, target_col, device=device)
                         for m in self.members])

    def predict_mean(self, feats, target_col, device="cpu") -> np.ndarray:
        return self.predict(feats, target_col, device).mean(axis=0)


def train_deep_ensemble(feats, delta, target_col, train_idx, val_idx, basis, mean_profile,
                        cfg: TrainConfig, model_seeds=(20261218, 7, 101),
                        device: str = "cpu", verbose: bool = True) -> EnsembleResult:
    members, metas = [], []
    for i, ms in enumerate(model_seeds):
        if verbose:
            print(f"  [ensemble] member {i + 1}/{len(model_seeds)} (model_seed={ms})")
        member_cfg = TrainConfig(**{**cfg.__dict__, "seed": ms})
        model, _, meta = train_model(feats, delta, target_col, train_idx, val_idx,
                                     basis, mean_profile, member_cfg, device=device,
                                     checkpoint_path=None, verbose=False)
        members.append(model)
        metas.append(meta | {"model_seed": ms})
    return EnsembleResult(members=members, member_metas=metas,
                          model_seeds=list(model_seeds))


def train_bagged_ensemble(feats, delta, target_col, train_idx, val_idx, basis, mean_profile,
                          cfg: TrainConfig, model_seeds=(20261218, 7, 101),
                          bag_fraction: float = 0.8, device: str = "cpu",
                          verbose: bool = True) -> EnsembleResult:
    """DIAGNOSTIC ONLY -- members additionally see different bootstrap subsets.

    Phase 2 item 7 specifies identical training targets and independent initialisation, so
    this is not the reported ensemble. It exists to test a specific hypothesis: that an
    init-only ensemble of a small, heavily-regularised, residual-on-mean model converges to
    near-identical solutions, leaving disagreement too small to track error. If bagging
    materially improves the uncertainty-error correlation, that diagnoses the cause and
    tells us what to change -- with evidence rather than assertion.
    """
    members, metas = [], []
    for i, ms in enumerate(model_seeds):
        rng = np.random.default_rng(ms)
        n = max(2, int(round(bag_fraction * len(train_idx))))
        bag = np.sort(rng.choice(train_idx, size=n, replace=False))
        if verbose:
            print(f"  [bagged] member {i + 1}/{len(model_seeds)} on {n} targets")
        member_cfg = TrainConfig(**{**cfg.__dict__, "seed": ms})
        model, _, meta = train_model(feats, delta, target_col, bag, val_idx, basis,
                                     mean_profile, member_cfg, device=device,
                                     checkpoint_path=None, verbose=False)
        members.append(model)
        metas.append(meta | {"model_seed": ms, "bag_size": int(n)})
    return EnsembleResult(members=members, member_metas=metas, model_seeds=list(model_seeds))


def mc_dropout_predictions(model, feats, target_col, n_passes: int = 30,
                           device: str = "cpu", seed: int = 0) -> np.ndarray:
    """DIAGNOSTIC -- keep dropout active at inference and sample. (n_passes, n_t, n_genes)."""
    import torch
    was_training = model.training
    model.train()                       # dropout on; no gradients are taken
    torch.manual_seed(seed)
    try:
        with torch.no_grad():
            out = []
            f = torch.as_tensor(feats, dtype=torch.float32, device=device)
            t = torch.as_tensor(target_col, dtype=torch.long, device=device)
            for _ in range(n_passes):
                out.append(model(f, t).cpu().numpy())
    finally:
        model.train(was_training)
    return np.stack(out)


# ---------------------------------------------------------------- uncertainty

def per_target_uncertainty(member_preds: np.ndarray,
                           control_delta: np.ndarray | None = None) -> dict:
    """Epistemic uncertainty per target from ensemble disagreement.

    `raw` is the mean over genes of the across-member standard deviation.

    `noise_adjusted` subtracts the per-gene measurement noise floor estimated from the
    non-targeting replicate rows before averaging, which is the one place this dataset
    genuinely supports separating epistemic spread from irreducible measurement noise.
    Disagreement below the noise floor carries no information and is clipped to zero.
    """
    if member_preds.shape[0] < 2:
        raise ValueError("need at least 2 members to measure disagreement")
    sd = member_preds.std(axis=0, ddof=1)                     # (n_targets, n_genes)
    out = {"raw": sd.mean(axis=1), "per_gene_sd": sd}
    if control_delta is not None:
        floor = control_delta.std(axis=0, ddof=1)[None, :]
        out["noise_adjusted"] = np.maximum(sd - floor, 0.0).mean(axis=1)
        # Measured on K562: the mean noise floor is ~0.104 while mean member disagreement is
        # ~0.013, so subtracting the floor clips nearly every gene to zero and throws away
        # the ranking. A per-gene signal-to-noise ratio keeps it, weighting each gene by how
        # large the disagreement is *relative* to that gene's own assay noise.
        out["snr"] = (sd / (floor + 1e-8)).mean(axis=1)
        out["noise_floor_mean"] = float(floor.mean())
    return out


def feature_distance_uncertainty(feats_query: np.ndarray, feats_labelled: np.ndarray,
                                 k: int = 10) -> np.ndarray:
    """Epistemic uncertainty as distance from the labelled set in frozen-prior space.

    A target whose gene priors sit far from anything the model was trained on is
    extrapolated rather than interpolated. This needs no ensemble at all and does not
    depend on members disagreeing, which matters here because measured disagreement is
    roughly an order of magnitude below the assay's own noise floor.
    """
    q = feats_query / (np.linalg.norm(feats_query, axis=1, keepdims=True) + 1e-9)
    l = feats_labelled / (np.linalg.norm(feats_labelled, axis=1, keepdims=True) + 1e-9)
    d = 1.0 - q @ l.T                                          # cosine distance
    k = int(min(k, d.shape[1]))
    return np.sort(d, axis=1)[:, :k].mean(axis=1)


def per_target_error(pred: np.ndarray, true: np.ndarray, target_col: np.ndarray) -> dict:
    """The held-out errors uncertainty is supposed to track."""
    pp = perturbation_discrimination_score(pred, true, target_col)["per_perturbation"]
    return {"mae": np.abs(pred - true).mean(axis=1),
            "rmse": np.sqrt(((pred - true) ** 2).mean(axis=1)),
            "one_minus_pds": 1.0 - pp}


def calibration_report(uncertainty: np.ndarray, error: dict,
                       effect_size: np.ndarray | None = None,
                       n_strata: int = 3) -> dict:
    """Spearman rho between uncertainty and error (Phase 2 item 9).

    Reported overall *and* stratified by effect size. The stratification is not decoration:
    Phase 1 measured that per-target error tracks effect size, so an unstratified rho can
    look excellent while the model has only learned to flag the null targets. Within-stratum
    rho is the honest test of whether uncertainty carries information beyond effect size.
    """
    out = {}
    for name, err in error.items():
        ok = np.isfinite(uncertainty) & np.isfinite(err)
        if ok.sum() < 3:
            out[f"spearman_{name}"] = float("nan")
            continue
        r = stats.spearmanr(uncertainty[ok], err[ok])
        out[f"spearman_{name}"] = float(r.statistic)
        out[f"spearman_{name}_pvalue"] = float(r.pvalue)

    if effect_size is not None:
        edges = np.quantile(effect_size, np.linspace(0, 1, n_strata + 1))
        strata = {}
        for s in range(n_strata):
            lo, hi = edges[s], edges[s + 1]
            m = (effect_size >= lo) & (effect_size <= hi if s == n_strata - 1
                                       else effect_size < hi)
            if m.sum() < 5:
                continue
            band = {}
            for name, err in error.items():
                ok = m & np.isfinite(uncertainty) & np.isfinite(err)
                if ok.sum() >= 5:
                    band[f"spearman_{name}"] = float(
                        stats.spearmanr(uncertainty[ok], err[ok]).statistic)
            band["n"] = int(m.sum())
            strata[f"effect_q{s + 1}"] = band
        out["stratified_by_effect_size"] = strata
        ok = np.isfinite(uncertainty)
        out["spearman_uncertainty_vs_effect_size"] = float(
            stats.spearmanr(uncertainty[ok], effect_size[ok]).statistic)
    return out


# ---------------------------------------------------------------- blending (item 4)

def blend(pred_a: np.ndarray, pred_b: np.ndarray, weight_a: float) -> np.ndarray:
    return weight_a * pred_a + (1.0 - weight_a) * pred_b


def choose_blend_weight(pred_a: np.ndarray, pred_b: np.ndarray, true_val: np.ndarray,
                        target_col_val: np.ndarray,
                        weights=(1.0, 0.75, 0.5, 0.25, 0.0)) -> dict:
    """Pick the blend weight on VALIDATION only (Phase 1.5 item 4).

    Returns every weight's validation score so the Pareto trade-off is visible, not just
    the argmax. The chosen weight is then applied unchanged to dev and final.
    """
    from .metrics import mae as mae_fn
    rows = []
    for w in weights:
        p = blend(pred_a, pred_b, w)
        rows.append({
            "weight_a": w,
            "pds": perturbation_discrimination_score(p, true_val, target_col_val)["pds"],
            "mae": mae_fn(p, true_val),
        })
    best = max(rows, key=lambda r: r["pds"])
    return {"grid": rows, "best_weight_a": best["weight_a"], "best_val_pds": best["pds"]}
