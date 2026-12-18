"""Safe index-only inference and evaluation facade."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from copy import deepcopy

import numpy as np

from virtualcell.inference import ModelRegistry
from virtualcell.services.datasets import ROOT, list_datasets as _list_datasets, load_dataset


class PredictionService:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.registry = ModelRegistry(self.root)
        self._line: str | None = None
        self._data: Any = None
        self._model: Any = None

    def list_datasets(self) -> list[str]:
        return list(_list_datasets())

    def list_models(self, line: str) -> list[dict]:
        if line not in self.list_datasets():
            raise ValueError(f"Unknown dataset: {line}")
        return self.registry.list_models(line)

    def _switch_dataset(self, line: str) -> None:
        if line not in self.list_datasets():
            raise ValueError(f"Unknown dataset: {line}")
        if line != self._line:
            self._line, self._data, self._model = line, load_dataset(line, root=self.root), None

    def load_model(self, line: str, name: str = "phase30", weights: dict | None = None) -> dict:
        self._switch_dataset(line)
        self._model = None
        self._model = self.registry.load(name, self._data, weights=weights)
        return self.get_model_metadata()

    def _require_model(self):
        if self._model is None:
            raise RuntimeError("Load a model before requesting predictions.")
        return self._model

    def get_model_metadata(self) -> dict:
        model = self._require_model()
        return deepcopy(model.metadata)

    def _indices(self, idx) -> np.ndarray:
        a = np.asarray(idx)
        if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError("idx must be a one-dimensional integer array")
        return a.astype(np.int64, copy=False)

    def _result(self, values: np.ndarray) -> dict:
        arr = np.asarray(values)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Model returned invalid delta predictions")
        return {"cell_line": self._line, "feature_order": self._data.gene_ensg.tolist(),
                "indices": [], "delta": arr.tolist()}

    def predict(self, idx) -> dict:
        i = self._indices(idx)
        out = self._result(self._require_model().predict(i))
        out["indices"] = i.tolist()
        return out

    def get_member_predictions(self, idx) -> dict:
        i = self._indices(idx)
        members = self._require_model().predict_members(i)
        return {k: {**self._result(v), "indices": i.tolist()} for k, v in members.items()}

    def get_uncertainty(self, idx) -> dict:
        i = self._indices(idx)
        delta, sigma, signals = self._require_model().predict_with_uncertainty(i)
        result = self._result(delta)
        result.update(indices=i.tolist(), estimated_absolute_error=None if sigma is None else np.asarray(sigma).tolist(),
                      signals={k: np.asarray(v).tolist() for k, v in signals.items()})
        return result

    def development_indices(self) -> list[int]:
        from .datasets import development_indices
        self._require_model()
        return development_indices(self._data).tolist()

    def list_development_targets(self) -> list[dict]:
        """Only development identifiers, in the same order as evaluation."""
        ids = self.development_indices()
        return [{"index": i, "key": str(self._data.target_key[i]),
                 "symbol": str(self._data.target_symbol[i])} for i in ids]

    def get_predicted_shifts(self, idx, limit: int = 10) -> list[dict]:
        """Largest absolute predicted deltas. Keep the sign and flag the self column."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Expected a limit between 1 and 100")
        q = self._indices(idx)
        pred = self._require_model().predict(q)
        d = self._data
        cols = d.target_col
        out = []
        for i, values in zip(q, pred):
            order = np.argsort(-np.abs(values), kind="stable")[:limit]
            shifts = [{"feature_index": int(j), "gene_id": str(d.gene_ensg[j]),
                       "symbol": str(d.gene_symbol[j]), "delta": float(values[j]),
                       "is_self": bool(j == cols[i])} for j in order]
            out.append({"index": int(i), "key": str(d.target_key[i]),
                        "symbol": str(d.target_symbol[i]), "shifts": shifts})
        return out

    def evaluate_development(self) -> dict:
        """Use the same native bulk evaluator and overlap proxy as Phase 3.0."""
        from ..phase27.evaluator import ControlNull, Evaluator

        ids = np.asarray(self.development_indices(), dtype=np.int64)
        d = self._data
        panel = Evaluator(d.target_key[ids], d.gene_ensg, d.target_col[ids],
                          d.delta[ids], ControlNull(d.control_delta))
        results = {}
        for name in ("full", "mean", "ridge"):
            model = self._require_model() if name == "full" else self.registry.load(name, d)
            results[name], _ = panel.score(model.predict(ids))
        return {"cell_line": self._line, "partition": "development",
                "model": self.get_model_metadata()["name"], "n": len(ids), "scores": results}
