from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pytest
from virtualcell.services.prediction_service import PredictionService


class FakeData:
    gene_ensg = np.array(["g1", "g2"])


class FakeModel:
    metadata = {"name": "fake"}
    def predict(self, idx):
        return np.ones((len(idx), 2), dtype=np.float32)
    def predict_members(self, idx):
        return {"a": self.predict(idx)}
    def predict_with_uncertainty(self, idx):
        return self.predict(idx), np.ones(len(idx)), {"distance": np.zeros(len(idx))}


def test_predict_json_and_feature_order():
    s = PredictionService()
    s._line, s._data, s._model = "K562", FakeData(), FakeModel()
    assert s.predict([2]) == {"cell_line": "K562", "feature_order": ["g1", "g2"],
                               "indices": [2], "delta": [[1.0, 1.0]]}


def test_reject_non_integer_or_multidimensional_indices():
    s = PredictionService()
    with pytest.raises(ValueError):
        s._indices([[1]])
    with pytest.raises(ValueError):
        s._indices([1.2])


def test_dataset_switch_resets_model(monkeypatch):
    s = PredictionService()
    monkeypatch.setattr("virtualcell.services.prediction_service._list_datasets", lambda: ["K562", "RPE1"])
    monkeypatch.setattr("virtualcell.services.prediction_service.load_dataset", lambda line, root: object())
    s._line, s._model = "K562", FakeModel()
    s._switch_dataset("RPE1")
    assert s._model is None


def test_named_metadata_and_signed_shifts():
    s = PredictionService()
    d = FakeData()
    d.target_key = np.array(["e1", "e2"])
    d.target_symbol = np.array(["A", "B"])
    d.gene_symbol = np.array(["x", "y"])
    d.target_col = np.array([-1, 1])
    m = FakeModel()
    m.predict = lambda q: np.array([[.2, -.4]])
    s._line, s._data, s._model = "K562", d, m
    s.development_indices = lambda: [1]
    assert s.list_development_targets() == [{"index": 1, "key": "e2", "symbol": "B"}]
    result = s.get_predicted_shifts([1], limit=1)
    assert result[0]["shifts"] == [{"gene_id": "g2", "feature_index": 1, "symbol": "y",
                                    "delta": -.4, "is_self": True}]
    with pytest.raises(ValueError):
        s.get_predicted_shifts([1], limit=0)
