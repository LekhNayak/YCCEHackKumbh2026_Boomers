"""The frozen Phase 3.0 predictor and its reloadable checkpoint.

The checkpoint stores the exact PCA basis, the frozen feature matrix and feature
ordering, every family's parameters, the stacking weights, the correction and the
uncertainty calibrator. As in every earlier phase the kernel is transductive, so
the matching archive is still required at load time to rebuild the observed
labels; the fingerprint is checked before anything is reconstructed.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from xgboost import XGBRegressor

from ..challengers import Geometry, Residual, reconstruct
from . import families as FAM
from . import stack as S

SCHEMA = 3


def affine(model, n_in, n_out):
    """Exact affine form of a fitted linear model, for a self-contained checkpoint."""
    probe = np.vstack([np.zeros((1, n_in)), np.eye(n_in)]).astype(np.float32)
    out = np.asarray(model.predict(probe)).reshape(n_in+1, n_out)
    return (out[1:] - out[0]).astype(np.float32), out[0].astype(np.float32)


class AffineFit:
    """Stored linear family: coefficients in the response-component space."""

    def __init__(self, g, weight, bias):
        self.g, self.weight, self.bias = g, weight, bias

    def predict(self, q):
        coeff = self.g.x[q] @ self.weight + self.bias
        return reconstruct(self.g, coeff.astype(np.float32), q)


class Phase30Model:
    """fit / predict / predict_members / predict_with_uncertainty / save / load."""

    def __init__(self, cfg, weights=None, correction="raw", calibrator=None,
                 metadata=None):
        self.cfg = cfg
        self.weights = dict(weights or {})
        self.correction = correction
        self.calibrator = calibrator
        self.metadata = dict(metadata or {})
        self.g = None
        self.fits = {}

    # ------------------------------------------------------------------ fit
    def fit(self, data, train_idx, seed=None):
        ids = np.asarray(train_idx, dtype=np.int64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Training rows must be unique")
        self.fingerprint = data.fingerprint
        self.floor = np.maximum(data.control_delta.std(0, ddof=1), 1.e-4)
        families = [k for k in self.cfg["families"] if self.weights.get(k, 1.)]
        self.g = Geometry(ids, data.delta[ids], data.target_col, data.target_symbol,
                          max_rank=self.cfg["rank"])
        self.fits = {k: FAM.fit_family(k, self.g, self.cfg["params"],
                                       self.cfg["model_seed"] if seed is None else seed)
                     for k in families}
        return self

    def _check(self, q):
        q = np.asarray(q, dtype=np.int64)
        if q.ndim != 1 or len(np.unique(q)) != len(q):
            raise ValueError("Query rows must be unique and one-dimensional")
        if np.intersect1d(self.g.ids, q).size:
            raise ValueError("Predictions must be for unseen targets")
        return q

    def parts(self, q):
        return S.fold_parts(self.g, self.fits, self._check(q), self.floor)

    # -------------------------------------------------------------- predict
    def predict(self, idx):
        return S.combine(self.parts(idx), self.weights, self.correction)

    def predict_members(self, idx):
        parts = self.parts(idx)
        return {k: parts[k] for k in parts["families"]}

    def predict_with_uncertainty(self, idx):
        q = self._check(idx)
        parts = S.fold_parts(self.g, self.fits, q, self.floor)
        pred = S.combine(parts, self.weights, self.correction)
        feats = S.uncertainty_features(self.fits, parts, self.g, q, self.weights)
        if self.calibrator is not None:
            sigma = np.maximum(S.apply_calibrator(self.calibrator, feats), 0.)
        else:
            sigma = feats["family_gap"]
        return pred, sigma.astype(np.float32), feats

    # ----------------------------------------------------------- checkpoint
    def state(self):
        g, state = self.g, {}
        for name, fit in self.fits.items():
            if name == "mlp":
                state["mlp"] = {"members": [m.state_dict() for m in fit.members],
                                "scale": torch.from_numpy(fit.scale),
                                "params": fit.p, "seeds": fit.seeds}
            elif name == "kernel":
                state["kernel"] = {"params": fit.p}
            elif name == "xgboost":
                state["xgboost"] = {"raw": bytes(fit.model.get_booster().save_raw(
                    raw_format="ubj")), "scale": torch.from_numpy(fit.scale),
                    "rank_out": fit.rank_out}
            else:
                weight, bias = affine(fit.model, g.x.shape[1], fit.rank_out)
                state[name] = {"weight": torch.from_numpy(weight),
                               "bias": torch.from_numpy(bias)}
        return {"schema": SCHEMA, "phase": "3.0", "fingerprint": self.fingerprint,
                "ids": g.ids.tolist(), "rank": self.cfg["rank"],
                "weights": self.weights, "correction": self.correction,
                "families": list(self.fits), "calibrator": self.calibrator,
                "feature_order": feature_order(g.x.shape[1]),
                "basis": torch.from_numpy(g.basis.copy()),
                "features": torch.from_numpy(g.x),
                "dip": float(g.dip), "cfg": self.cfg, "metadata": self.metadata,
                "fits": state}

    def save(self, path):
        tmp = Path(path).with_suffix(".part")
        torch.save(self.state(), tmp)
        os.replace(tmp, path)
        return os.path.getsize(path)

    @classmethod
    def load(cls, path, data, *, expected_ids=None):
        st = torch.load(path, map_location="cpu", weights_only=False)
        if st["schema"] != SCHEMA or st["phase"] != "3.0":
            raise ValueError("Unsupported checkpoint schema")
        if st["fingerprint"] != data.fingerprint:
            raise ValueError("Checkpoint and archive disagree")
        if st.get("feature_order") != feature_order(st["features"].shape[1]):
            raise ValueError("Input feature order mismatch")
        if st["features"].shape[0] != len(data.delta) or st["basis"].shape[1] != data.delta.shape[1]:
            raise ValueError("Checkpoint panel shape mismatch")
        obj = cls(st["cfg"], st["weights"], st["correction"], st["calibrator"],
                  st["metadata"])
        obj.fingerprint = st["fingerprint"]
        obj.floor = np.maximum(data.control_delta.std(0, ddof=1), 1.e-4)
        ids = np.asarray(st["ids"], dtype=np.int64)
        if expected_ids is not None and not np.array_equal(expected_ids, ids):
            raise ValueError("Unexpected training rows in Phase 3.0 checkpoint")
        g = obj.g = Geometry(ids, data.delta[ids], data.target_col, data.target_symbol,
                             st["rank"])
        g.basis, g.x = st["basis"].numpy(), st["features"].numpy()
        g.coeff = (g.y - g.mean) @ g.basis.T
        if abs(g.dip - st["dip"]) > 1e-6:
            raise ValueError("Self-knockdown constant changed")
        for name in st["families"]:
            saved = st["fits"][name]
            if name == "mlp":
                fit = FAM.MlpFit.__new__(FAM.MlpFit)
                fit.g, fit.p, fit.seeds = g, saved["params"], saved["seeds"]
                fit.scale = saved["scale"].numpy()
                fit.members = []
                for weights in saved["members"]:
                    member = Residual(g.x.shape[1], fit.p["rank_out"], fit.p["width"],
                                      fit.p["dropout"])
                    member.load_state_dict(weights)
                    fit.members.append(member.eval())
            elif name == "kernel":
                fit = FAM.KernelFit(g, saved["params"])
            elif name == "xgboost":
                fit = FAM.TreeFit.__new__(FAM.TreeFit)
                fit.g, fit.rank_out = g, saved["rank_out"]
                fit.scale = saved["scale"].numpy()
                fit.model = XGBRegressor(n_jobs=1, device="cpu")
                fit.model.load_model(bytearray(saved["raw"]))
            else:
                fit = AffineFit(g, saved["weight"].numpy(), saved["bias"].numpy())
            obj.fits[name] = fit
        return obj


def feature_order(width):
    """Documented input layout: leading response components then column statistics."""
    tail = ["col_mean", "col_sd", "col_absmax", "measured_flag"]
    return [f"pc{i+1}" for i in range(width-len(tail))] + tail
