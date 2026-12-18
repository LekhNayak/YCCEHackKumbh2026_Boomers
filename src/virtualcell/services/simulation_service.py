"""One service per dashboard session. Replay is display-only."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from math import isfinite
from functools import wraps
from threading import RLock
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch
from threadpoolctl import threadpool_limits

from .datasets import ROOT, load_dataset, list_datasets
from ..simulation.engine import Engine
from ..simulation.protocol import ENSEMBLES, MODELS, POLICIES, SimulationConfig, partitions
from ..simulation.evaluation import summarize


@contextmanager
def single_thread():
    """One BLAS and one torch intra-op thread, restored afterwards (scripts set this via env)."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        torch.set_num_threads(before)


def _locked(fn):
    @wraps(fn)
    def call(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return call


def _validate_replay(record, data=None):
    """Validate the exported shape, split and budget without loading a model."""
    if record["schema"] != 1 or record["mode"] not in ("live", "replay"):
        raise ValueError("Unsupported replay format")
    cfg = SimulationConfig(**record["config"])
    arms = {"selected", *(f"random:{s}" for s in cfg.random_seeds)}
    curves = record["curves"]
    if set(curves) != arms | {"mean", "ridge"} or set(record["history"]) != arms:
        raise ValueError("Missing baseline or inconsistent arms")
    for arm, curve in curves.items():
        for row in curve:
            if not isinstance(row, dict):
                raise ValueError(f"Invalid score row for {arm}")
            for metric in ("pds", "mae", "des_surrogate", "delta_pearson_degs"):
                value = row[metric]
                if value is None and metric in ("des_surrogate", "delta_pearson_degs"):
                    continue
                if (type(value) not in (int, float) or not isfinite(value)
                        or (metric == "pds" and not 0 <= value <= 1)
                        or (metric == "mae" and value < 0)):
                    raise ValueError(f"Invalid {metric} for {arm}")
    summary = summarize(curves)
    if record["summary"] != summary:
        raise ValueError("Stored summary does not match curves")
    ids = record["initial_indices"]
    pool = record["pool_indices"]
    panel = record["evaluation_indices"]
    all_rows = ids + pool + panel
    if (not panel or len(ids) != cfg.initial or len(pool) < cfg.batch*cfg.rounds
            or any(type(i) is not int or i < 0 for i in all_rows)
            or len(set(all_rows)) != len(all_rows)):
        raise ValueError("Invalid split in replay")
    if data is not None:
        if data.cell_line != cfg.dataset or data.fingerprint != record["fingerprint"]:
            raise ValueError("Replay and dataset disagree")
        expected = partitions(data.target_key, cfg, data.target_symbol)
        if any(expected[k].tolist() != actual for k, actual in
               (("initial_idx", ids), ("candidate_idx", pool), ("eval_idx", panel))):
            raise ValueError("Replay partition disagrees with the configured seeds")
    if set(record["audit"]) != arms or len(record["round_seconds"]) != summary["n_rounds"]:
        raise ValueError("Missing timing or budget audit")
    for arm, rows in record["history"].items():
        audit = record["audit"][arm]
        if (audit["rounds_completed"] != len(rows) or audit["labels_revealed"] != len(rows)*cfg.batch
                or audit["batch_size"] != cfg.batch or audit["total_budget"] != cfg.batch*cfg.rounds
                or not all(audit[k] is True for k in ("all_batches_exact_size", "no_duplicate_labels",
                                                      "all_within_pool", "budget_respected"))):
            raise ValueError("Invalid oracle audit")
        available = set(pool)
        if len(rows) != summary["n_rounds"]:
            raise ValueError("History length disagrees with scores")
        for rnd, row in enumerate(rows, 1):
            batch = row["indices"]
            if (row["round"] != rnd or row["labelled"] != cfg.initial + rnd*cfg.batch
                    or len(batch) != cfg.batch or len(set(batch)) != cfg.batch
                    or any(type(i) is not int or i not in available for i in batch)):
                raise ValueError(f"Bad batch in {arm}, round {rnd}")
            diag = row["diagnostics"]
            if diag["rule"] != (cfg.policy if arm == "selected" else "random"):
                raise ValueError("Stored batch policy disagrees with configuration")
            if "targets" in diag:
                if [item["index"] for item in diag["targets"]] != batch:
                    raise ValueError("Batch metadata disagrees with selected indices")
                if data is not None and any(
                        item["symbol"] != str(data.target_symbol[i]) or
                        item["key"] != str(data.target_key[i]) for item, i in zip(diag["targets"], batch)):
                    raise ValueError("Target metadata mismatch")
            available.difference_update(batch)


class SimulationService:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self._lock = RLock()  # one live run per service: concurrent steps would race on the oracles
        self._data = {}       # one archive only, replaced on dataset change
        self.reset_simulation()

    @staticmethod
    def list_datasets():
        return list_datasets()

    @staticmethod
    def list_policies():
        return list(POLICIES)

    @staticmethod
    def list_models():
        return list(MODELS)

    @staticmethod
    def list_ensembles():
        return list(ENSEMBLES)

    @_locked
    def reset_simulation(self):
        self._engine = self._record = None
        self._load_seconds = 0.
        return self.get_simulation_status()

    def initialize_simulation(self, config: SimulationConfig | None = None, **options):
        if config is not None and options:
            raise ValueError("Specify either a SimulationConfig or keyword options")
        cfg = config or SimulationConfig.from_file(self.root/"configs/simulation.json", **options)
        with self._lock:
            self.reset_simulation()
            start = perf_counter()
            if cfg.dataset not in self._data:
                self._data = {cfg.dataset: load_dataset(cfg.dataset, self.root)}
            self._load_seconds = perf_counter() - start
            with single_thread():
                self._engine = Engine(self._data[cfg.dataset], cfg, self.root)
            return self.get_simulation_status()

    @_locked
    def load_replay(self, path, *, verify_dataset=False):
        self.reset_simulation()
        record = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        try:
            data = None
            if verify_dataset:
                data = load_dataset(record["config"]["dataset"], self.root)
            json.dumps(record, allow_nan=False)
            _validate_replay(record, data)
        except (KeyError, TypeError, AttributeError, IndexError) as err:
            raise ValueError(f"Unsupported replay file: {err!r}") from err
        record["mode"] = "replay"
        record["partition_verified"] = verify_dataset
        self._record = record
        return self.get_simulation_status()

    def _live(self):
        if self._engine is None:
            raise RuntimeError("Initialize a live simulation first. Replay is read-only.")
        return self._engine

    def run_next_round(self):
        with self._lock, single_thread():
            return self._live().step()

    def run_full_simulation(self, callback: Callable[[dict], None] | None = None):
        engine = self._live()
        while True:
            with self._lock:
                if engine is not self._engine:
                    raise RuntimeError("Simulation reset or replaced during the run")
                if engine.round == engine.config.rounds:
                    return self.get_baseline_comparison()
                progress = self.run_next_round()
            if callback is not None:
                callback(progress)

    @_locked
    def get_simulation_status(self):
        if self._engine is not None:
            return self._engine.progress()
        if self._record is None:
            return {"mode": "idle", "round": 0, "complete": False}
        s = self._record["summary"]
        return {"mode": "replay", "dataset": self._record["config"]["dataset"],
                "round": s["n_rounds"], "complete": s["complete"],
                "partition_verified": self._record["partition_verified"]}

    def _read(self, key):
        if self._record is not None:
            return self._record[key]
        engine = self._live()
        if engine.failed:
            raise RuntimeError("Reset failed simulation before reading results")
        return getattr(engine, key)

    @_locked
    def get_learning_curves(self):
        return {k: [{key: row[key] for key in ("pds", "mae", "des_surrogate",
                                                "delta_pearson_degs")} for row in rows]
                for k, rows in self._read("curves").items()}

    @_locked
    def get_evaluation_metrics(self, arm="selected", round_index=None):
        curves = self._read("curves")
        if arm not in curves:
            raise ValueError(f"Unknown arm {arm!r}. Expected one of {list(curves)}")
        rows = curves[arm]
        i = len(rows)-1 if round_index is None else round_index
        if type(i) is not int or not 0 <= i < len(rows):
            raise ValueError("Round has not been scored")
        return deepcopy(rows[i])

    def verify_native_scores(self):
        with self._lock, single_thread():
            engine = self._live()
            if engine.failed:
                raise RuntimeError("Reset failed simulation before reading results")
            return engine.verify_native_scores(self._data[engine.config.dataset].gene_ensg)

    @_locked
    def get_acquisition_history(self):
        return deepcopy(self._read("history"))

    @_locked
    def get_run_metadata(self):
        """Small context for a chart, without copying any scatter data."""
        if self._record is not None:
            return deepcopy({k: self._record[k] for k in ("config", "settings", "fingerprint")})
        engine = self._live()
        return {"config": engine.config.as_dict(), "settings": deepcopy(engine.settings),
                "fingerprint": engine.fingerprint}

    @_locked
    def get_batch_details(self, round_index: int):
        """Align explanations with a completed batch. Older exports have fewer fields."""
        rows = self._read("history")["selected"]
        if type(round_index) is not int or not 1 <= round_index <= len(rows):
            raise ValueError("Request a completed acquisition round, starting at 1")
        row = rows[round_index-1]
        diag = row["diagnostics"]
        policy = diag["rule"]
        n = len(row["indices"])
        first_random = n - diag.get("random_slots", 0)
        reasons = {
            "random": "uniform random sample",
            "hybrid": "variance reduction weighted by model spread and disagreement",
            "calibrated_hybrid": "variance reduction weighted by estimated error and disagreement",
            "coverage": "coverage of similar unlabelled rows",
            "diversity": "distance from previously represented rows",
            "uncertainty": "largest ensemble spread",
            "variance_reduction": "variance reduction on other rows",
            "combined": "ensemble spread with a redundancy penalty",
            "calibrated_combined": "estimated error with a redundancy penalty",
        }
        out = []
        for j, i in enumerate(row["indices"]):
            def at(sequence):
                return sequence[j] if j < len(sequence) else None
            info = at(diag.get("targets", [])) or {"index": i}
            signals = {k: at(v) for k, v in diag.get("pre_query", {}).items()}
            out.append({**info, **signals, "position": j+1,
                        "reason": reasons[policy] if j < first_random else "uniform exploration",
                        "marginal_gain": at(diag.get("marginal_gains", [])),
                        "priority_weight": at(diag.get("priority_weights", []))})
        return {"round": round_index, "policy": policy, "batch": out}

    def get_baseline_comparison(self):
        return summarize(self.get_learning_curves())

    @_locked
    def export_results(self, path=None):
        if self._record is not None:
            record = deepcopy(self._record)
        else:
            record = self._live().results()
            record["load_seconds"] = self._load_seconds
        if path is not None:
            payload = json.dumps(record, allow_nan=False, separators=(",", ":"))
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as out:
                out.write(payload)
        return record
