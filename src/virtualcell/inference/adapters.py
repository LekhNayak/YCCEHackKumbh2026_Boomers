"""Uniform, index-based access to frozen models. No archive is returned to clients."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np


class PredictorAdapter:
    """Wrap an existing fitted model, baseline, single family or mixture."""

    def __init__(self, metadata, splits, predict, members=None, uncertainty=None):
        self.metadata = deepcopy(metadata)
        self._blocked = np.union1d(splits["train_idx"], splits["final_idx"])
        self._n = splits["n_targets"]
        self._predict = predict
        self._members = members
        self._uncertainty = uncertainty

    def _idx(self, idx):
        q = np.asarray(idx)
        if q.ndim != 1 or q.dtype.kind not in "iu" or not len(q):
            raise ValueError("Expected a nonempty vector of integer panel indices")
        if (q < 0).any() or (q >= self._n).any() or len(np.unique(q)) != len(q):
            raise ValueError("Duplicate or invalid row index")
        if np.intersect1d(q, self._blocked).size:
            raise ValueError("Training and protected final rows are excluded")
        return q.astype(np.int64, copy=False)

    @staticmethod
    def _valid(value, shape):
        x = np.asarray(value, dtype=np.float32)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Invalid model output shape or non-finite values")
        return x

    def predict(self, idx):
        q = self._idx(idx)
        return self._valid(self._predict(q), (len(q), self.metadata["n_features"]))

    def predict_members(self, idx):
        q = self._idx(idx)
        if self._members is None:
            return {self.metadata["name"]: self.predict(q)}
        return {k: self._valid(x, (len(q), self.metadata["n_features"]))
                for k, x in self._members(q).items()}

    def predict_with_uncertainty(self, idx):
        q = self._idx(idx)
        if self._uncertainty:
            delta, sigma, signals = self._uncertainty(q)
        else:
            delta, sigma, signals = self.predict(q), None, {}
            if self._members is not None:
                parts = self.predict_members(q)
                if len(parts) > 1:
                    signals["family_gap"] = np.stack(list(parts.values())).std(0, ddof=1).mean(1)
        return (self._valid(delta, (len(q), self.metadata["n_features"])),
                None if sigma is None else self._valid(sigma, (len(q),)),
                {k: self._valid(v, (len(q),)) for k, v in signals.items()})

    def save(self, path):
        """Save a reference to the local version, never a second copy of its weights."""
        with Path(path).open("x", encoding="utf-8") as out:
            json.dump(self.metadata, out, allow_nan=False, indent=2)


def checkpoint_adapter(path, data, meta, splits):
    """Use the same restoration code and exact corrections as the training scripts."""
    kind = meta["kind"]
    if kind == "phase30":
        from ..phase30.model import Phase30Model
        model = Phase30Model.load(path, data, expected_ids=splits["train_idx"])
        meta.update(weights=model.weights, correction=model.correction,
                    uncertainty="calibrated estimated MAE")
        predict, members = model.predict, model.predict_members
        uncertainty = model.predict_with_uncertainty
    elif kind == "phase27":
        from ..phase27.ensemble import FAMILIES, combine, load_fitted
        model, state, floor = load_fitted(path, data, expected_ids=splits["train_idx"])
        meta.update(weights=dict(zip(FAMILIES, state["weights"])), correction=state["correction"])

        def predict(q):
            return combine(model.components(q, floor), state["weights"], state["correction"])

        def members(q):
            parts = model.components(q, floor)
            return {k: parts[k] for k in FAMILIES}

        uncertainty = None
    elif kind == "phase26":
        from ..phase26.fidelity import load_fitted, variants
        model, state, floor = load_fitted(path, data, expected_ids=splits["train_idx"])
        meta.update(recipe=state["recipe"], correction=state["variant"])

        def predict(q):
            return next(variants(model, q, state["recipe"], floor, [state["variant"]]))[1]

        def members(q):
            deep, kernel, _ = model.components(q)
            return {"mlp": deep, "kernel": kernel}

        uncertainty = None
    else:
        raise ValueError(f"No checkpoint reader for {kind}")
    if not np.array_equal(model.g.ids, splits["train_idx"]):
        raise ValueError("Expected the canonical supervised training rows")
    return PredictorAdapter(meta, splits, predict, members, uncertainty)
