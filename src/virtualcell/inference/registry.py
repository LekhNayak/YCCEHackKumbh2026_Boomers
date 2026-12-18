"""Config-driven versioned registry for local, trusted checkpoint bundles."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..baselines import PerturbationMeanBaseline, RidgeLinearBaseline
from ..challengers import Geometry
from ..splits import make_target_splits
from .adapters import PredictorAdapter, checkpoint_adapter


def panel_digest(data):
    fields = [*data.target_key, *data.target_symbol, *data.gene_ensg, *data.gene_symbol]
    return sha256("\n".join(fields).encode()).hexdigest()


class ModelRegistry:
    def __init__(self, root: Path, config: dict | None = None):
        self.root = Path(root).resolve()
        self.config = (deepcopy(config) if config is not None else json.loads(
            (self.root/"configs/inference.json").read_text(encoding="utf-8-sig")))

    def register(self, name, spec, *, replace=False):
        """Register another version under a new key, or explicitly replace an entry."""
        if not name or not spec.get("kind") or not spec.get("version"):
            raise ValueError("Specify model name, kind and version")
        if name in self.config["models"] and not replace:
            raise ValueError("Model already registered")
        self.config["models"][name] = deepcopy(spec)

    def list_models(self, line):
        if line not in self.config["panels"]:
            raise ValueError(f"Unknown panel {line}")
        return [{"name": name, "cell_line": line, "kind": spec["kind"],
                 "version": spec["version"]} for name, spec in self.config["models"].items()]

    def load_reference(self, path, data):
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        model = self.load(saved["name"], data, saved.get("mixture"))
        if model.metadata != saved:
            raise ValueError("Reference no longer matches local model version or archive")
        return model

    def load(self, name: str, data, weights: dict | None = None):
        line = data.cell_line
        manifest = self.config["panels"].get(line)
        if not manifest or manifest["fingerprint"] != data.fingerprint:
            raise ValueError("Incompatible cell line or dataset fingerprint")
        if manifest["order_sha256"] != panel_digest(data):
            raise ValueError("Target or feature order mismatch")
        splits = make_target_splits(data.target_key)
        ids = splits["train_idx"]
        specs = self.config["models"]
        if weights is not None and specs.get(name, {}).get("kind") != "ensemble":
            raise ValueError("Weights are only accepted for configurable ensembles")
        # Scope the cache to this single load. No state survives a dataset swap.
        cache = {}

        def build(key, parents=()):
            if key in parents or key not in specs:
                raise ValueError(f"Cyclic or unknown model {key!r}")
            if key in cache:
                return cache[key]
            spec = specs[key]
            kind = spec["kind"]
            meta = dict(name=key, version=spec["version"], kind=kind, cell_line=line,
                        fingerprint=data.fingerprint, n_features=len(data.gene_ensg),
                        n_train=len(ids), uncertainty="unavailable")
            if kind in {"phase26", "phase27", "phase30"}:
                path = (self.root/spec["path"].format(line=line)).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError("Only repository-local checkpoints are allowed")
                meta.update(path=path.relative_to(self.root).as_posix(),
                            digest=sha256(path.read_bytes()).hexdigest(), uncertainty="family gap")
                model = checkpoint_adapter(path, data, meta, splits)
            elif kind == "family":
                parent = build(spec["parent"], parents+(key,))
                family = spec["family"]
                meta.update(parent=parent.metadata, family=family)
                model = PredictorAdapter(meta, splits, lambda q: parent.predict_members(q)[family])
            elif kind == "mean":
                fit = PerturbationMeanBaseline().fit(data.delta[ids])
                model = PredictorAdapter(meta, splits, lambda q: fit.predict(len(q), len(data.gene_ensg)))
            elif kind == "ridge":
                g = Geometry(ids, data.delta[ids], data.target_col, data.target_symbol, max_rank=128)
                meta["alpha"] = float(spec.get("alpha", 10))
                fit = RidgeLinearBaseline(meta["alpha"]).fit(g.x[ids], g.y)
                model = PredictorAdapter(meta, splits, lambda q: fit.predict(g.x[q]))
            elif kind == "vcnext":
                from ..vcnext.serve import build_vcnext_model
                model = build_vcnext_model(data, self.root, splits=splits, meta=meta,
                                           rank=int(spec.get("rank", 32)),
                                           gain=spec.get("gain"))
            elif kind == "ensemble":
                mix = weights if key == name and weights is not None else _mixture(spec)
                if not isinstance(mix, dict) or not mix:
                    raise ValueError("Expected a mapping from model names to weights")
                values = np.asarray(list(mix.values()), dtype=float)
                if (values.ndim != 1 or (values < 0).any() or not np.isfinite(values).all()
                        or not np.isfinite(values.sum()) or values.sum() <= 0):
                    raise ValueError("Expected finite, nonnegative weights with positive sum")
                members = {k: build(k, parents+(key,)) for k in mix if float(mix[k]) > 0}
                meta.update(mixture={k: float(v) for k, v in mix.items()},
                            components={k: m.metadata for k, m in members.items()},
                            uncertainty="family gap" if len(members) > 1 else "unavailable")
                ratios = {k: float(mix[k])/values.sum() for k in members}

                def parts(q):
                    return {k: m.predict(q) for k, m in members.items()}

                def combined(q):
                    return sum(float(ratios[k])*v for k, v in parts(q).items())

                model = PredictorAdapter(meta, splits, combined, parts)
            else:
                raise ValueError(f"Unknown adapter kind {kind!r}")
            cache[key] = model
            return model

        return build(name)


def _mixture(spec):
    names = spec["members"]
    values = spec.get("weights", [1.]*len(names))
    if len(names) != len(values) or len(set(names)) != len(names):
        raise ValueError("Expected one weight per distinct model")
    return dict(zip(names, values))
