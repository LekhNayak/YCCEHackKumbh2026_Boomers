"""Live fits consume compact visible rows. This module never receives the archive."""
from __future__ import annotations

from copy import copy

import numpy as np
from sklearn.model_selection import KFold

from ..acquisition import select_batch
from ..baselines import RidgeLinearBaseline
from ..challengers import Geometry, Prediction, Predictor
from ..phase26.fidelity import select_initial, variants
from ..phase26.policies import propose
from ..validation25 import fit_plan, score
from .protocol import mlp_grid


class LivePredictor:
    """Freeze selection and uncertainty calibration on the initial labels only."""

    def __init__(self, model, ids, y, cols, names, controls, cfg):
        self.model, self.cfg = model, cfg
        self.cols, self.names = cols, names
        self.floor = np.maximum(controls.std(0, ddof=1), 1.e-4)
        if model == "phase26":
            self.plan = fit_plan(ids, y, cols, names, self.floor, cfg)
            choice = select_initial(ids, y, cols, names, self.floor, controls, cfg, self.plan)
            self.variant = choice["variant"]
            self.recipe = self.plan.recipe
            self.metadata = {"recipe": self.recipe, "epochs": self.plan.epochs,
                             "variant": self.variant, "model_seeds": cfg["model_seeds"],
                             "calibration_target": "initial OOF reference MAE"}
        elif model == "phase30":
            self._fit_stack(ids, y)
        else:
            raise ValueError("Unsupported live predictor")

    def _fit_stack(self, ids, y):
        # The production stack's weights, tuning and calibration saw more than
        # the 300 seed labels. Only its family code is reused in this arm.
        cv = KFold(self.cfg["folds"], shuffle=True, random_state=self.cfg["fold_seed"])
        parts, signals = [], []
        for tr, held in cv.split(ids):
            fit = self.fit(ids[tr], y[tr])
            neural, kernel, risk = fit.components(ids[held])
            parts.append((held, neural, kernel))
            signals.append(risk)
        self._grid = {}
        self.dataset = self.cfg["dataset"]
        choices = self.cfg.get("compare_ensembles", [self.cfg["ensemble"]])
        weights = dict.fromkeys(w for item in choices for w in mlp_grid(item, self.dataset))
        for weight in weights:
            pred = np.empty_like(y)
            for h, a, b in parts:
                pred[h] = weight*a + (1.-weight)*b
            result = score(pred, y, self.cols[ids])
            self._grid[weight] = (result["pds"], -result["mae"], np.abs(pred-y).mean(1))
        self._order = np.concatenate([h for h, _, _ in parts])
        self._features = self.features(np.vstack(signals))
        self._configure(self.cfg["ensemble"])

    def with_ensemble(self, ensemble):
        """Use only cached initial out-of-fold statistics, never evaluation outcomes."""
        predictor = copy(self)
        predictor._configure(ensemble)
        return predictor

    def _configure(self, ensemble):
        from ..phase30.stack import fit_calibrator
        allowed = mlp_grid(ensemble, self.dataset)
        if not set(allowed).issubset(self._grid):
            raise ValueError("This run did not cross-fit the requested ensemble")
        self.recipe = max(allowed, key=lambda w: self._grid[w][:2])
        errors = self._grid[self.recipe][2]
        self.calibrator = fit_calibrator(self._features, errors[self._order])
        self.metadata = {"ensemble": ensemble, "weights": {"mlp": self.recipe, "kernel": 1.-self.recipe},
                         "correction": "raw", "calibration_target": "initial OOF stack MAE",
                         "model_seed": self.cfg["model_seeds"][0], "mlp_magnitude": .1,
                         "kernel": "family defaults", "epochs": self.cfg["epochs"][0]}
        w = dict(zip([*self.calibrator["keys"], "bias"], self.calibrator["w"]))
        self.metadata["calibrator_weights"] = w
        # NNLS can zero every signal but mlp_sd, which makes calibrated a monotone map of raw.
        self.metadata["calibrated_rank_equals_raw"] = w["mlp_sd"] > 0 and all(
            v == 0. for k, v in w.items() if k not in ("mlp_sd", "bias"))

    @staticmethod
    def features(risk):
        return {"mlp_sd": risk[:, 0], "family_gap": risk[:, 4], "distance": risk[:, 2]}

    def fit(self, ids, y):
        g = Geometry(ids, y, self.cols, self.names)
        if self.model == "phase26":
            return Predictor(g, self.cfg["model_seeds"], self.plan.epochs)
        return StackFit(g, self.cfg)

    def estimate(self, risk):
        if self.model == "phase26":
            return self.plan.expected_mae(risk)
        from ..phase30.stack import apply_calibrator
        return np.maximum(apply_calibrator(self.calibrator, self.features(risk)), 0.)

    def predict(self, fitted, q):
        out = fitted.predict(q, self.recipe, self.floor)
        if self.model == "phase26" and self.variant != "reference":
            out.pred = next(variants(fitted, q, self.recipe, self.floor, (self.variant,)))[1]
        return out.pred, out.risk[:, 0], self.estimate(out.risk)

    def select(self, fitted, candidates, policy, seed, rnd):
        # Compute each signal before the reveal. Keep the picked rows only.
        g = fitted.g
        risk = None
        if policy in ("hybrid", "calibrated_hybrid", "uncertainty", "combined",
                      "calibrated_combined"):
            risk = fitted.predict(candidates, self.recipe, self.floor).risk
        if policy in ("combined", "calibrated_combined"):
            u = self.estimate(risk) if policy == "calibrated_combined" else risk[:, 0]
            picks = select_batch("combined", candidates, None, u, g.ids, self.cfg["batch"],
                                 feats=g.x[candidates], labelled_feats=g.x[g.ids])
            note = {"rule": policy, "mean_pool_signal": float(u.mean())}
        else:
            picks, note = propose(policy, candidates, fitted, self, self.floor, self.cfg,
                                  seed, rnd, pool_risk=risk)
        if risk is None:
            picked_risk = fitted.predict(picks, self.recipe, self.floor).risk
        else:
            positions = {i: j for j, i in enumerate(candidates)}
            picked_risk = risk[[positions[i] for i in picks]]
        note["pre_query"] = {
            "mlp_sd": picked_risk[:, 0].tolist(),
            "family_gap": picked_risk[:, 4].tolist(),
            "estimated_mae": self.estimate(picked_risk).tolist(),
        }
        return picks, note


class StackFit:
    """Phase 3.0 families sharing one visible geometry with the live ridge."""

    def __init__(self, g, cfg):
        from ..phase30.families import KernelFit, MlpFit
        self.g = g
        self.mlp = MlpFit(g, {"epochs": cfg["epochs"][0], "magnitude": .1},
                          seed=cfg["model_seeds"][0])
        self.kernel = KernelFit(g)
        self.ridge = RidgeLinearBaseline().fit(g.x[g.ids], g.y)

    def components(self, q):
        neural = self.mlp.predict(q)
        kernel = self.kernel.predict(q)
        spread = np.concatenate([self.mlp.member_predictions(b).std(0, ddof=1).mean(1)
                                 for b in np.array_split(q, (len(q)+63)//64)])
        distance, match = self.g.coverage(q)
        # Existing Hybrid consumes risk columns 0 and 4.
        risk = np.column_stack((spread, np.zeros_like(spread), distance, match,
                                np.abs(neural-kernel).mean(1)))
        return neural, kernel, risk

    def predict(self, q, recipe, floor):
        a, b, risk = self.components(q)
        return Prediction(recipe*a + (1.-recipe)*b, risk)
