"""Stepwise paired simulation. Only the oracle can supply new training labels."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from time import perf_counter

import numpy as np

from ..oracle import VirtualOracle
from ..services.datasets import ROOT
from .evaluation import EvaluationPanel, summarize
from .models import LivePredictor
from .protocol import SimulationConfig, partitions


@dataclass
class Arm:
    oracle: VirtualOracle
    ids: np.ndarray
    labels: np.ndarray
    seed: int


class Engine:
    """One isolated experiment. Each arm owns its oracle and visible rows."""

    def __init__(self, data, config: SimulationConfig, root=ROOT):
        start = perf_counter()
        if config.dataset != data.cell_line:
            raise ValueError("Dataset and simulation configuration disagree")
        self.config = config
        self.round = 0
        self.failed = False
        self.fingerprint = data.fingerprint
        cfg = json.loads((root/"configs/phase26.json").read_text(encoding="utf-8-sig"))
        cfg.update(initial=config.initial, rounds=config.rounds, batch=config.batch,
                   dataset=config.dataset, ensemble=config.ensemble)
        split = partitions(data.target_key, config, data.target_symbol)
        ids, pool = split["initial_idx"], split["candidate_idx"]
        self.initial, self.pool = ids, pool
        self.eval_ids = split["eval_idx"]
        self._panel = EvaluationPanel(data, self.eval_ids)
        self._panel.metadata["domain_status"] = (
            "symbol_group_holdout" if config.split_mode == "grouped" else "in_distribution")
        self._symbols = data.target_symbol.copy()
        self._keys = data.target_key.copy()
        y = data.delta[ids].copy()
        # The paired-screen model reads the OTHER cell line. That archive is fixed before
        # the run and holds no recipient label, so it is built here -- where the archive
        # already lives -- and handed to the live factory as plain aligned data.
        prior = None
        if config.model == "vcnext":
            from ..vcnext.serve import donor_prior_for
            prior = donor_prior_for(data, root)
        self._predictor = LivePredictor(config.model, ids, y, data.target_col,
                                        data.target_symbol, data.control_delta, cfg,
                                        prior=prior)
        self._model = self._predictor.fit(ids, y)
        self._arms = {}
        for name, seed in [("selected", cfg["acquisition_seed"])] + [
                (f"random:{s}", s) for s in config.random_seeds]:
            oracle = VirtualOracle(data.delta, pool, config.batch, config.rounds)
            self._arms[name] = Arm(oracle, ids, y, seed)
        self.history = {k: [] for k in self._arms}
        self.curves = {k: [] for k in [*self._arms, "ridge", "mean"]}
        self.timings = []
        self.settings = {k: cfg[k] for k in ("fold_seed", "folds", "noise",
                                              "acquisition_seed", "exploration_fraction")}
        self.settings.update(self._predictor.metadata)
        self.settings.update(source="refit_on_initial_labels", checkpoint_loaded=False)
        self.settings["baseline_labels"] = "ridge and mean share the selected arm's labels"
        self._score("selected", self._model)
        for name in self._arms:
            if name != "selected":
                self.curves[name].append(self.curves["selected"][0])
        self.initialization_seconds = perf_counter() - start

    def _score(self, name, fitted):
        q = self.eval_ids
        pred, raw, calibrated = self._predictor.predict(fitted, q)
        self.curves[name].append(self._panel.score(pred, raw, calibrated))
        if name == "selected":
            g = fitted.g
            ridge = fitted.ridge.predict(g.x[q])
            self.curves["ridge"].append(self._panel.score(ridge))
            self.curves["mean"].append(self._panel.score(np.broadcast_to(g.mean, pred.shape)))

    def verify_native_scores(self, genes):
        """Compare the current selected arm with cell-eval2 outside the timed loop."""
        from ..phase27.evaluator import bulk_scores
        q = self.eval_ids
        pred, _, _ = self._predictor.predict(self._model, q)
        values = bulk_scores(self._keys[q], genes, self._panel.cols, self._panel.labels,
                             pred, include_l1=False)
        row = self.curves["selected"][self.round]
        native = {"pds": float(values["pds_cosine"].mean()), "mae": float(values["mae"].mean())}
        diff = {k: abs(v-row[k]) for k, v in native.items()}
        # Float32 cosine comparisons can move a rank around a near-tie.
        return {"round": self.round, "native": native, "absolute_difference": diff,
                "within_tolerance": diff["pds"] <= 1.e-4 and diff["mae"] <= 1.e-6}

    def _advance(self, name, arm, rnd):
        start = perf_counter()
        policy = self.config.policy if name == "selected" else "random"
        candidates = arm.oracle.remaining_candidates()
        if name != "selected":
            from ..acquisition import random_acquisition
            rng = np.random.default_rng(np.random.SeedSequence([arm.seed, rnd]))
            picks = random_acquisition(candidates, self.config.batch, rng)
            note = {"rule": "random"}
        else:
            picks, note = self._predictor.select(self._model, candidates, policy, arm.seed, rnd)
        if name == "selected":
            note["targets"] = [{"index": int(i), "symbol": str(self._symbols[i]),
                                "key": str(self._keys[i])} for i in picks]
        revealed = arm.oracle.query(picks)
        arm.ids = np.r_[arm.ids, picks]
        arm.labels = np.vstack([arm.labels, revealed])
        fit_start = perf_counter()
        fitted = self._predictor.fit(arm.ids, arm.labels)
        score_start = perf_counter()
        self._score(name, fitted)
        end = perf_counter()
        if name == "selected":
            self._model = fitted
        self.history[name].append({"round": rnd, "indices": picks.tolist(),
                                   "labelled": len(arm.ids), "diagnostics": note})
        if rnd == self.config.rounds:
            arm.oracle.assert_protocol_satisfied()
        return {"acquisition": fit_start-start, "training": score_start-fit_start,
                "prediction_and_scoring": end-score_start, "total": end-start}

    def step(self):
        if self.failed or self.round >= self.config.rounds:
            raise RuntimeError("This run is closed. Reset to start another simulation.")
        try:
            timing = {k: self._advance(k, arm, self.round+1) for k, arm in self._arms.items()}
        except BaseException:
            # A failed or cancelled refit may already have debited the oracle.
            self.failed = True
            raise
        self.timings.append(timing)
        self.round += 1
        return self.progress()

    def progress(self):
        return {"mode": "live", "dataset": self.config.dataset, "round": self.round,
                "labelled": self.config.initial + self.config.batch*self.round,
                "complete": self.round == self.config.rounds, "failed": self.failed,
                "latest_pds": {k: rows[self.round]["pds"] for k, rows in self.curves.items()}}

    def results(self):
        if self.failed:
            raise RuntimeError("Simulation failed during a round. Reset before running again.")
        return deepcopy({"schema": 1, "mode": "live", "config": self.config.as_dict(),
                         "fingerprint": self.fingerprint, "settings": self.settings,
                         "initial_indices": self.initial.tolist(), "pool_indices": self.pool.tolist(),
                         "evaluation_indices": self.eval_ids.tolist(), "curves": self.curves,
                         "history": self.history, "summary": summarize(self.curves),
                         "audit": {k: a.oracle.audit() for k, a in self._arms.items()},
                         "initialization_seconds": self.initialization_seconds,
                         "round_seconds": self.timings})
