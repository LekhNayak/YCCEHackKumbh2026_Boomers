"""Simulated wet-lab oracle over archived benchmark labels (Phase 2 items 10-11).

This is a software evaluation interface, nothing more: it reveals rows of a
pre-existing, already-published Replogle measurement matrix. No experiment is
performed or proposed.

The leakage guarantees are enforced here rather than trusted to the caller:

* the label matrix is private to the instance and never handed out whole;
* only indices inside the declared candidate pool can be queried;
* a target already revealed cannot be queried again;
* a round must request exactly `batch_size` distinct targets;
* the round and total budgets are hard limits, not conventions.

An acquisition policy therefore physically cannot read a label it has not paid for, which
is the property the rules require ("do not simulate Oracle access by secretly reading all
held-out labels before selection").
"""

from __future__ import annotations

import numpy as np


class OracleViolation(RuntimeError):
    """Raised when a query would break a budget or leakage rule."""


class VirtualOracle:
    def __init__(self, delta: np.ndarray, candidate_idx: np.ndarray,
                 batch_size: int = 20, n_rounds: int = 10):
        # Name-mangled and never exposed: no public attribute returns the full matrix.
        candidates = np.asarray(candidate_idx)
        if (candidates.ndim != 1 or candidates.dtype.kind not in "iu"
                or len(np.unique(candidates)) != len(candidates)
                or (candidates < 0).any() or (candidates >= len(delta)).any()
                or batch_size < 1 or n_rounds < 1):
            raise OracleViolation("Invalid pool or budget")
        self.__labels = delta
        self._pool = set(int(i) for i in candidate_idx)
        self.batch_size = int(batch_size)
        self.n_rounds = int(n_rounds)
        self.total_budget = self.batch_size * self.n_rounds
        self._revealed: list[int] = []
        self.log: list[dict] = []

        if len(self._pool) < self.total_budget:
            raise OracleViolation(
                f"candidate pool holds {len(self._pool)} targets but the protocol needs "
                f"{self.total_budget} ({self.n_rounds} rounds x {self.batch_size})")

    # ---------------------------------------------------------------- state
    @property
    def revealed_idx(self) -> np.ndarray:
        return np.array(sorted(self._revealed), dtype=np.int64)

    @property
    def rounds_used(self) -> int:
        return len(self.log)

    @property
    def labels_used(self) -> int:
        return len(self._revealed)

    def remaining_candidates(self) -> np.ndarray:
        """What a policy is allowed to choose from. Indices only -- never labels."""
        return np.array(sorted(self._pool - set(self._revealed)), dtype=np.int64)

    # ---------------------------------------------------------------- query
    def query(self, indices) -> np.ndarray:
        """Reveal one round. Returns labels for `indices`, in the given order."""
        batch = np.asarray(indices)
        if batch.ndim != 1 or batch.dtype.kind not in "iu":
            raise OracleViolation("Expected a vector of integer positions")
        idx = batch.tolist()

        if self.rounds_used >= self.n_rounds:
            raise OracleViolation(
                f"round budget exhausted: {self.n_rounds} rounds already used")
        if len(idx) != self.batch_size:
            raise OracleViolation(
                f"a round must request exactly {self.batch_size} targets, got {len(idx)}")
        if len(set(idx)) != len(idx):
            raise OracleViolation("duplicate targets within the requested batch")
        outside = set(idx) - self._pool
        if outside:
            raise OracleViolation(
                f"{len(outside)} requested targets are outside the candidate pool, "
                f"e.g. {sorted(outside)[:3]}")
        repeats = set(idx) & set(self._revealed)
        if repeats:
            raise OracleViolation(
                f"{len(repeats)} targets were already revealed, e.g. {sorted(repeats)[:3]}")
        if self.labels_used + len(idx) > self.total_budget:
            raise OracleViolation(
                f"total budget {self.total_budget} would be exceeded")

        self._revealed.extend(idx)
        self.log.append({"round": self.rounds_used + 1, "requested": list(idx),
                         "labels_used_after": self.labels_used,
                         "remaining_candidates": int(len(self._pool) - self.labels_used)})
        return self.__labels[idx].copy()

    # ---------------------------------------------------------------- audit
    def audit(self) -> dict:
        flat = [i for r in self.log for i in r["requested"]]
        return {
            "rounds_completed": self.rounds_used,
            "labels_revealed": self.labels_used,
            "batch_size": self.batch_size,
            "total_budget": self.total_budget,
            "all_batches_exact_size": all(len(r["requested"]) == self.batch_size
                                          for r in self.log),
            "no_duplicate_labels": len(flat) == len(set(flat)),
            "all_within_pool": set(flat).issubset(self._pool),
            "budget_respected": self.labels_used <= self.total_budget,
        }

    def assert_protocol_satisfied(self) -> None:
        a = self.audit()
        expected = {
            "rounds_completed": self.n_rounds,
            "labels_revealed": self.total_budget,
            "all_batches_exact_size": True,
            "no_duplicate_labels": True,
            "all_within_pool": True,
            "budget_respected": True,
        }
        bad = {k: (a[k], v) for k, v in expected.items() if a[k] != v}
        if bad:
            raise OracleViolation(f"protocol not satisfied: {bad}")
