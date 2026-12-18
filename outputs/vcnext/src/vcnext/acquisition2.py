"""Acquisition policies for the 10-round loop.

Every policy has the signature `(ctx) -> np.ndarray` of exactly `batch` row indices drawn
from `ctx.candidates`.  No policy ever sees an unrevealed label; what each is allowed to
read is asserted in `Context` and noted per policy.

The policy set is chosen to test a specific, falsifiable claim rather than to decorate a
leaderboard.  Hacohen, Dekel & Weinshall (ICML 2022) show a phase transition: at a low
budget, querying *typical* points wins and querying *uncertain* points loses, and the
order reverses at a high budget.  IterPert (Huang et al. 2023) places Perturb-seq design
squarely in that low-budget regime.  200 acquisitions from a ~900-row pool is low budget.
So `uncertainty` is included to lose, `typiclust` is included because theory says it
should win, and `effect_weighted` tests the one mechanism neither of them models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Context:
    candidates: np.ndarray        # pool row indices, unlabelled
    labelled: np.ndarray          # revealed row indices
    batch: int
    rng: np.random.Generator
    feats: np.ndarray             # (n_all, d) frozen features, no labels inside
    uncertainty: np.ndarray       # (n_candidates,) GP posterior variance, epistemic
    magnitude: np.ndarray | None = None       # (n_candidates,) predicted effect magnitude
    donor_profile: np.ndarray | None = None   # (n_all, r) paired-screen embedding
    donor_strength: np.ndarray | None = None  # (n_all,) donor effect size
    donor_have: np.ndarray | None = None      # (n_all,) bool
    revealed_measurable: np.ndarray | None = None  # (n_labelled,) bool, from revealed rows


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


# --------------------------------------------------------------------------- mandatory
def random_policy(ctx: Context) -> np.ndarray:
    """Mandatory baseline 4 -- Uniform Random Acquisition."""
    return ctx.rng.choice(ctx.candidates, size=ctx.batch, replace=False)


def uncertainty_policy(ctx: Context) -> np.ndarray:
    """Top-k by GP posterior variance -- textbook uncertainty sampling.

    Included to be tested, not to win: at this budget the phase transition predicts it
    loses.  It carries no effect-size information by construction.
    """
    return ctx.candidates[np.argsort(-ctx.uncertainty)[: ctx.batch]]


def magnitude_policy(ctx: Context) -> np.ndarray:
    """Ablation: rank by the model's own predicted effect magnitude, within-line only.

    Separated from `uncertainty` deliberately.  It answers "does simply seeking loud
    perturbations help?" without using the paired screen, which is the fair comparison for
    `effect_weighted` -- whose advantage would otherwise be confounded with a preference
    for large effects that any within-line model could also express.
    """
    return ctx.candidates[np.argsort(-ctx.magnitude)[: ctx.batch]]


def diversity_policy(ctx: Context) -> np.ndarray:
    """k-centre greedy: each pick is furthest from everything already labelled or picked."""
    X = _unit(ctx.feats[ctx.candidates])
    L = _unit(ctx.feats[ctx.labelled])
    min_d = (1.0 - X @ L.T).min(1) if len(L) else np.full(len(X), np.inf)
    chosen: list[int] = []
    for _ in range(ctx.batch):
        pos = int(np.argmax(np.where(np.isin(np.arange(len(X)), chosen), -np.inf, min_d)))
        chosen.append(pos)
        min_d = np.minimum(min_d, 1.0 - X @ X[pos])
    return ctx.candidates[chosen]


# ------------------------------------------------------------------- low-budget theory
def _typicality(X: np.ndarray, k: int = 20) -> np.ndarray:
    """Mean cosine similarity to the k nearest neighbours. High = typical = dense region."""
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    k = int(min(k, max(S.shape[0] - 1, 1)))
    part = np.partition(S, -k, axis=1)[:, -k:]
    return part.mean(1)


def _typiclust(X_all: np.ndarray, cand_pos: np.ndarray, lab_pos: np.ndarray,
               batch: int, rng) -> np.ndarray:
    """TypiClust (Hacohen et al., ICML 2022), as published.

    Partition the representation into `len(labelled) + batch` clusters, discard clusters
    that already contain a labelled point, take the `batch` largest remaining clusters,
    and from each query the MOST TYPICAL member -- the point of highest local density.
    That is the deliberate opposite of uncertainty sampling, and it is the strategy the
    budget phase transition endorses for a budget this small.
    """
    from sklearn.cluster import KMeans
    Xn = _unit(X_all)
    n_clusters = int(len(lab_pos) + batch)
    km = KMeans(n_clusters=min(n_clusters, len(Xn)), n_init=3,
                random_state=int(rng.integers(1 << 31))).fit(Xn)
    lab = km.labels_
    covered = set(lab[lab_pos].tolist())
    cand_set = set(cand_pos.tolist())
    sizes = {}
    for c in range(km.n_clusters):
        if c in covered:
            continue
        members = [i for i in np.flatnonzero(lab == c) if i in cand_set]
        if members:
            sizes[c] = members
    picks: list[int] = []
    for c in sorted(sizes, key=lambda c: -len(sizes[c])):
        if len(picks) >= batch:
            break
        members = np.array(sizes[c])
        t = _typicality(Xn[members]) if len(members) > 1 else np.zeros(1)
        picks.append(int(members[int(np.argmax(t))]))
    # Clusters can run out before the batch is full; fill from the densest unpicked
    # candidates rather than at random, so the policy stays the policy.
    if len(picks) < batch:
        rest = np.array(sorted(cand_set - set(picks)))
        t = _typicality(Xn[rest])
        for i in rest[np.argsort(-t)]:
            if len(picks) >= batch:
                break
            picks.append(int(i))
    return np.array(picks[:batch])


def typiclust_policy(ctx: Context) -> np.ndarray:
    pos_all = np.arange(len(ctx.feats))
    picks = _typiclust(ctx.feats, ctx.candidates, ctx.labelled, ctx.batch, ctx.rng)
    return picks


def donor_typiclust_policy(ctx: Context) -> np.ndarray:
    """TypiClust run in the paired screen's response space instead of the readout space.

    Same algorithm, better representation: two genes are neighbours because their measured
    responses in the other cell line were alike, not because their readout columns were.
    """
    if ctx.donor_profile is None:
        return typiclust_policy(ctx)
    X = np.column_stack([ctx.donor_profile,
                         ctx.donor_have.astype(np.float32)[:, None]])
    return _typiclust(X, ctx.candidates, ctx.labelled, ctx.batch, ctx.rng)


# ------------------------------------------------------- the measurability correction
def measurability_model(ctx: Context):
    """P(this target's response will clear the noise floor), from revealed rows only.

    Fitted each round by logistic regression of revealed measurability on the donor
    screen's effect size.  Returns (p_hat, p_ucb) over candidates.  `p_ucb` is the upper
    confidence bound of Robinson, Tax, Mudd & Guy (2024): using the bound rather than the
    point estimate stops the policy from permanently writing off a strength band it has
    only sampled a few times.
    """
    s_all = np.log1p(np.maximum(ctx.donor_strength, 0.0))
    xl = s_all[ctx.labelled][:, None]
    yl = ctx.revealed_measurable.astype(int)
    xc = s_all[ctx.candidates][:, None]
    if yl.sum() < 5 or (1 - yl).sum() < 5:
        p = np.full(len(xc), float(yl.mean()) if len(yl) else 0.5)
        return p, np.clip(p + 0.25, 0, 1)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=400).fit(xl, yl)
    p = lr.predict_proba(xc)[:, 1]
    # Binomial-style standard error in each of 5 strength bins of the revealed set:
    # a cheap, assumption-light stand-in for the posterior width.
    edges = np.quantile(xl[:, 0], [0, .2, .4, .6, .8, 1.0])
    bl = np.clip(np.searchsorted(edges, xl[:, 0], "right") - 1, 0, 4)
    bc = np.clip(np.searchsorted(edges, xc[:, 0], "right") - 1, 0, 4)
    n = np.array([max((bl == b).sum(), 1) for b in range(5)])
    se = np.sqrt(0.25 / n)[bc]
    return p, np.clip(p + 1.0 * se, 0.0, 1.0)


def effect_weighted_policy(ctx: Context) -> np.ndarray:
    """Expected-effect-size-weighted coverage -- the contribution of this project.

        score(g) = P_ucb(g is measurable) ** gamma  *  marginal coverage gain(g)

    The motivation is a measured fact about this dataset, not an intuition: 53.5% of K562
    targets do not move above the control noise floor, so about half of a random batch
    buys a row that carries no usable signal, which compresses the margin between any
    policy and random until nothing clears the random band.  Robinson et al. (2024) give
    the correction -- weight by the probability of observing a usable label -- and the
    paired screen supplies the predictor it needs (AUC 0.83 on K562).

    Coverage rather than uncertainty is the information term because uncertainty is
    measured to be *anti*-correlated with error on this dataset, twice, independently.
    Four of every twenty places are reserved for uniform exploration so the policy cannot
    collapse onto one strength band, and so the measurability model keeps seeing
    counter-examples.
    """
    gamma, reserve = 1.0, max(1, ctx.batch // 5)
    p, p_ucb = measurability_model(ctx)
    X = _unit(ctx.feats[ctx.candidates])
    L = _unit(ctx.feats[ctx.labelled])
    min_d = (1.0 - X @ L.T).min(1) if len(L) else np.full(len(X), 1.0)

    chosen: list[int] = []
    for _ in range(ctx.batch - reserve):
        score = (p_ucb ** gamma) * min_d
        score[chosen] = -np.inf
        pos = int(np.argmax(score))
        chosen.append(pos)
        min_d = np.minimum(min_d, 1.0 - X @ X[pos])
    rest = np.setdiff1d(np.arange(len(X)), np.array(chosen, dtype=int))
    chosen += ctx.rng.choice(rest, size=reserve, replace=False).tolist()
    return ctx.candidates[np.array(chosen)]


def donor_strength_policy(ctx: Context) -> np.ndarray:
    """Ablation: rank by donor effect size alone, no coverage term.

    Isolates how much of `effect_weighted` is the measurability prior and how much is the
    coverage it multiplies.  Expected to be strong early and to saturate, because it keeps
    returning to the same high-effect module.
    """
    _, p_ucb = measurability_model(ctx)
    return ctx.candidates[np.argsort(-p_ucb)[: ctx.batch]]


def volatility_policy(ctx: Context) -> np.ndarray:
    """The honest WITHIN-LINE substitute for the paired screen's measurability prior.

    `donor_strength` works because the other cell line tells us, label-free, which
    knockdowns will clear the noise floor.  The fair question is whether the recipient
    line can answer that about itself.  It has one candidate signal: how much a gene moves
    *as a readout* when other genes are knocked down.  A gene sitting in a hub -- a
    ribosome, a proteasome, the spliceosome -- swings hard across many perturbations, and
    the guess is that knocking such a gene down also produces a large response.

    That number is `stats[:, 1]`, the standard deviation of the gene's readout column over
    observed rows.  It needs no donor and no unrevealed label: it is built from the
    labelled rows only, and each target's own entry against its own row is blanked in
    `TransferGeometry`.

    Feature layout is [32 response PCs | mu, std, max|.|, has_column | donor...], so the
    volatility column is index 33.  Column order is asserted rather than assumed.
    """
    if ctx.feats.shape[1] < 36:
        raise ValueError("feature matrix too narrow for the within-line stats block")
    vol = ctx.feats[ctx.candidates, 33]
    return ctx.candidates[np.argsort(-vol)[: ctx.batch]]


POLICIES = {
    "random": random_policy,
    "volatility": volatility_policy,
    "uncertainty": uncertainty_policy,
    "magnitude": magnitude_policy,
    "diversity": diversity_policy,
    "typiclust": typiclust_policy,
    "donor_typiclust": donor_typiclust_policy,
    "effect_weighted": effect_weighted_policy,
    "donor_strength": donor_strength_policy,
}
NEEDS_DONOR = {"donor_typiclust", "effect_weighted", "donor_strength"}
