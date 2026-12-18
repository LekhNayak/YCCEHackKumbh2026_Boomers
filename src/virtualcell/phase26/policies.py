"""Batch design over archived training rows only. No access to evaluation inputs."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import rankdata

from .. import acquisition as A
from ..challengers import normalise


def similarity(g, rows):
    """Positive semidefinite mixture using only visible-label-derived features.

    The radial kernel is on standardized PCs. Missing readouts have no PC
    similarity to each other. Identity variance remains for unmatched cases.
    """
    x = normalise(g.x[rows].astype(np.float64))
    measured = (g.cols[rows] >= 0).astype(float)
    rbf = np.exp(2. * (np.clip(x @ x.T, -1., 1.) - 1.))
    rbf *= measured[:, None] * measured[None, :]
    rbf.flat[::len(rows)+1] = 1.
    corr = g.profile[rows].astype(np.float64)
    corr = corr @ corr.T
    cov = .40*rbf + .25*corr**2 * (.4 + .6*corr)
    for key, weight in zip(g.keys, (.30, .25, .45)):
        k = key[rows]
        cov += .35 * weight * (k[:, None] == k[None, :])
    return cov


def conditional_covariance(matrix, n, noise):
    """Condition the pool on the observed rows without inverting the Gram matrix."""
    if noise <= 0 or not 0 < n < len(matrix):
        raise ValueError("Require positive ridge noise and nonempty observed and pool sets")
    obs = matrix[:n, :n].copy()
    obs.flat[::n+1] += noise
    z = solve_triangular(cholesky(obs, lower=True), matrix[:n, n:], lower=True)
    return matrix[n:, n:] - z.T @ z


def other_gain(cov, available, noise):
    """Summed variance reduction on other unselected examples per possible pick."""
    masked = cov[available]
    gain = np.einsum("ij,ij->j", masked, masked)
    diag = cov.diagonal()
    gain = np.maximum(gain - diag**2, 0.) / (diag + noise)
    gain[~available] = -np.inf
    return gain


def _rank(x):
    return (rankdata(x, method="average") - .5) / len(x)


def greedy_variance(cov, batch, noise, weights=None):
    """Use a rank-one posterior update after every selection within the batch."""
    if batch > len(cov) or batch < 1 or noise <= 0:
        raise ValueError("Invalid variance-reduction budget or regularisation")
    cov = cov.copy()
    available = np.ones(len(cov), dtype=bool)
    picks, marginal = [], []
    for _ in range(batch):
        gain = other_gain(cov, available, noise)
        utility = gain if weights is None else gain * weights
        j = int(np.argmax(utility))
        picks.append(j)
        marginal.append(float(gain[j]))
        c = cov[:, j].copy()
        cov -= np.outer(c, c) / (noise + c[j])
        available[j] = False
    return np.array(picks), marginal


def greedy_coverage(matrix, n, batch):
    """Facility location. Cover neighbors that labelled rows do not represent well."""
    best = matrix[n:, :n].max(1)
    links = matrix[n:, n:].copy()
    np.fill_diagonal(links, 0.)
    picks, marginal = [], []
    available = np.ones(len(best), dtype=bool)
    for _ in range(batch):
        gains = np.maximum(links - best[:, None], 0.)
        gains[~available] = 0.
        gain = gains.sum(0)
        gain[~available] = -np.inf
        j = int(np.argmax(gain))
        if gain[j] <= 1.e-12:
            j = int(np.argmin(np.where(available, best, np.inf)))
        marginal.append(float(gain[j]))
        picks.append(j)
        available[j] = False
        best = np.maximum(best, links[:, j])
    return np.array(picks), marginal


def propose(policy, candidates, model, plan, floor, cfg, seed, rnd, *, pool_risk=None):
    """One simulated batch. All data passed here can be computed before a query."""
    g = model.g
    batch = cfg["batch"]
    if (len(np.unique(candidates)) != len(candidates) or len(candidates) < batch or
            np.intersect1d(g.ids, candidates).size):
        raise ValueError("Expected a unique pool disjoint from observed indices")
    rng = np.random.default_rng(np.random.SeedSequence([seed, rnd]))
    note = {"rule": policy}
    if policy in ("random", "diversity", "uncertainty"):
        raw = None
        if policy == "uncertainty":
            if pool_risk is None:
                pool_risk = model.predict(candidates, plan.recipe, floor).risk
            raw = pool_risk[:, 0]
        picked = A.select_batch(policy, candidates, None, raw, g.ids, batch,
                                feats=g.x[candidates], labelled_feats=g.x[g.ids], rng=rng)
    elif policy in ("coverage", "variance_reduction", "hybrid", "calibrated_hybrid"):
        n = len(g.ids)
        gram = similarity(g, np.r_[g.ids, candidates])
        if policy == "coverage":
            positions, gains = greedy_coverage(gram, n, batch)
        else:
            noise = cfg["noise"]
            cov = conditional_covariance(gram, n, noise)
            free, weights = 0, None
            if policy in ("hybrid", "calibrated_hybrid"):
                # Keep selection dominated by information shared with other rows.
                risk = (pool_risk if pool_risk is not None else
                        model.predict(candidates, plan.recipe, floor).risk)
                signal = plan.estimate(risk) if policy == "calibrated_hybrid" else risk[:, 0]
                weights = .5 + .5*_rank(signal) + .5*_rank(risk[:, 4])
                free = min(batch-1, round(batch * cfg["exploration_fraction"]))
            positions, gains = greedy_variance(cov, batch-free, noise, weights)
            if free:
                remaining = np.setdiff1d(np.arange(len(candidates)), positions)
                positions = np.r_[positions, rng.choice(remaining, free, replace=False)]
            note["random_slots"] = free
            if weights is not None and pool_risk is not None:
                note["priority_weights"] = weights[positions[:batch-free]].tolist()
        picked = candidates[positions]
        note["marginal_gains"] = gains
    else:
        raise ValueError(f"Unknown policy {policy}")
    if (len(picked) != batch or len(np.unique(picked)) != batch
            or not np.isin(picked, candidates).all()):
        raise AssertionError("Policy did not produce a valid batch")
    distance, matched = g.coverage(picked)
    note.update(mean_distance=float(distance.mean()), symbol_match_rate=float(matched.mean()))
    return picked, note

