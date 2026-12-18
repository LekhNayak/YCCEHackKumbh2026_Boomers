"""Acquisition policies for the 10-round loop (Phase 2 items 12-13).

Every policy has the same signature and sees only what a policy is entitled to see:
candidate indices, the model's predictions and uncertainties for those candidates, and the
frozen feature space. None of them receives a label.

Phase 1 measured that per-target error tracks effect size, which predicts that pure
uncertainty sampling will spend its budget on the loudest perturbations -- the ones already
predicted best -- and may well lose to random. That is the stated failure mode in the
problem statement, so `diversity` and `combined` are not decoration: they are the
hypotheses the evidence actually supports.
"""

from __future__ import annotations

import numpy as np


def _standardize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def random_acquisition(candidates: np.ndarray, batch_size: int, rng: np.random.Generator,
                       **_) -> np.ndarray:
    """Mandatory baseline 4 -- Uniform Random Acquisition."""
    return rng.choice(candidates, size=batch_size, replace=False)


def uncertainty_acquisition(candidates: np.ndarray, batch_size: int,
                            uncertainty: np.ndarray, **_) -> np.ndarray:
    """Top-k by ensemble disagreement. The naive policy, included to be tested."""
    return candidates[np.argsort(-uncertainty)[:batch_size]]


def diversity_acquisition(candidates: np.ndarray, batch_size: int, feats: np.ndarray,
                          labelled_feats: np.ndarray | None = None, **_) -> np.ndarray:
    """k-centre greedy in the frozen feature space: cover the space, ignore uncertainty.

    Each pick is the candidate furthest from everything already labelled or selected, so a
    batch spans distinct regions instead of 20 members of one co-regulated module.
    """
    X = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    if labelled_feats is not None and len(labelled_feats):
        L = labelled_feats / (np.linalg.norm(labelled_feats, axis=1, keepdims=True) + 1e-9)
        min_d = (1.0 - X @ L.T).min(axis=1)
    else:
        min_d = np.full(len(X), np.inf)

    chosen: list[int] = []
    for _ in range(batch_size):
        pos = int(np.argmax(np.where(np.isfinite(min_d), min_d, 1e9)))
        if pos in chosen:                                   # degenerate tie
            pos = int(next(i for i in np.argsort(-min_d) if i not in chosen))
        chosen.append(pos)
        min_d = np.minimum(min_d, 1.0 - X @ X[pos])
    return candidates[chosen]


def combined_acquisition(candidates: np.ndarray, batch_size: int, uncertainty: np.ndarray,
                         feats: np.ndarray, labelled_feats: np.ndarray | None = None,
                         lambda_redundancy: float = 1.0, **_) -> np.ndarray:
    """Uncertainty with a greedy redundancy penalty against the batch already chosen.

        score(g) = z(uncertainty) - lambda * max_similarity(g, already selected)
    """
    X = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    u = _standardize(uncertainty)
    if labelled_feats is not None and len(labelled_feats):
        L = labelled_feats / (np.linalg.norm(labelled_feats, axis=1, keepdims=True) + 1e-9)
        max_sim = (X @ L.T).max(axis=1)
    else:
        max_sim = np.zeros(len(X))

    chosen: list[int] = []
    for _ in range(batch_size):
        score = u - lambda_redundancy * max_sim
        score[chosen] = -np.inf
        pos = int(np.argmax(score))
        chosen.append(pos)
        max_sim = np.maximum(max_sim, X @ X[pos])
    return candidates[chosen]


POLICIES = {
    "random": random_acquisition,
    "uncertainty": uncertainty_acquisition,
    "diversity": diversity_acquisition,
    "combined": combined_acquisition,
}


def select_batch(policy: str, candidates: np.ndarray, predictions: np.ndarray,
                 uncertainty: np.ndarray, previously_tested_genes: np.ndarray,
                 batch_size: int = 20, feats: np.ndarray | None = None,
                 labelled_feats: np.ndarray | None = None,
                 rng: np.random.Generator | None = None, **kwargs) -> np.ndarray:
    """The API the problem statement specifies. Returns `batch_size` distinct indices."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; known: {sorted(POLICIES)}")
    candidates = np.asarray(candidates)
    if len(candidates) < batch_size:
        raise ValueError(f"only {len(candidates)} candidates for a batch of {batch_size}")
    if len(set(candidates.tolist()) & set(np.asarray(previously_tested_genes).tolist())):
        raise ValueError("candidate pool still contains already-tested targets")

    picked = POLICIES[policy](
        candidates=candidates, batch_size=batch_size, uncertainty=uncertainty,
        predictions=predictions, feats=feats, labelled_feats=labelled_feats,
        rng=rng if rng is not None else np.random.default_rng(0), **kwargs)
    picked = np.asarray(picked, dtype=np.int64).ravel()
    if len(picked) != batch_size or len(set(picked.tolist())) != batch_size:
        raise ValueError(f"{policy} returned {len(set(picked.tolist()))} distinct of "
                         f"{batch_size} requested")
    if not np.isin(picked, candidates).all():
        raise ValueError('Selection outside the available candidate pool')
    return picked


def alc_auc(round_scores: list[float]) -> float:
    """Area under the learning curve, normalised to the number of rounds.

    Trapezoidal over rounds 1..N so a run is summarised by one number. For an error curve
    lower is better; for a score curve (PDS) higher is better.
    """
    y = np.asarray(round_scores, dtype=np.float64)
    if len(y) < 2:
        return float(y.mean()) if len(y) else float("nan")
    return float((0.5 * (y[0] + y[-1]) + y[1:-1].sum()) / (len(y) - 1))


def replay_auc(curve):
    """Input includes the initial score. Integrate post-query rounds only."""
    if len(curve) < 2 or not np.isfinite(curve).all():
        raise ValueError("Expected a baseline followed by finite post-query scores")
    return alc_auc(curve[1:])
