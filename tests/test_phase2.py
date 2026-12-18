"""Self-checks for the Phase 2 machinery: oracle guarantees, policies, ALC-AUC.

    python tests/test_phase2.py

The oracle tests matter most. They are the evidence that the no-leakage and budget rules
are enforced by the code rather than trusted to the caller.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from virtualcell import acquisition as A                       # noqa: E402
from virtualcell import ensemble as E                          # noqa: E402
from virtualcell.oracle import OracleViolation, VirtualOracle  # noqa: E402

rng = np.random.default_rng(0)
LABELS = rng.normal(size=(500, 40))
POOL = np.arange(100, 400)


def _oracle(**kw):
    return VirtualOracle(LABELS, POOL, **{"batch_size": 20, "n_rounds": 10, **kw})


def test_oracle_returns_the_requested_rows():
    o = _oracle()
    pick = POOL[:20]
    got = o.query(pick)
    assert got.shape == (20, 40)
    assert np.allclose(got, LABELS[pick]), "oracle must return the archived rows unchanged"
    assert o.labels_used == 20 and o.rounds_used == 1


def test_oracle_rejects_wrong_batch_size():
    o = _oracle()
    for bad in (POOL[:19], POOL[:21], POOL[:1]):
        try:
            o.query(bad)
        except OracleViolation:
            pass
        else:
            raise AssertionError(f"batch of {len(bad)} should be refused")
    assert o.labels_used == 0, "a refused call must not reveal anything"


def test_oracle_rejects_duplicates_within_a_batch():
    o = _oracle()
    try:
        o.query(np.concatenate([POOL[:19], POOL[:1]]))
    except OracleViolation:
        pass
    else:
        raise AssertionError("duplicates within a batch should be refused")
    assert o.labels_used == 0


def test_oracle_rejects_targets_outside_the_pool():
    o = _oracle()
    outside = np.array([0])                       # not in POOL
    try:
        o.query(np.concatenate([POOL[:19], outside]))
    except OracleViolation:
        pass
    else:
        raise AssertionError("out-of-pool targets should be refused")
    assert o.labels_used == 0


def test_oracle_rejects_repeat_queries_across_rounds():
    o = _oracle()
    o.query(POOL[:20])
    try:
        o.query(np.concatenate([POOL[:1], POOL[20:39]]))
    except OracleViolation:
        pass
    else:
        raise AssertionError("already-revealed targets should be refused")
    assert o.labels_used == 20


def test_oracle_enforces_round_and_total_budget():
    o = _oracle(n_rounds=2)
    o.query(POOL[:20]); o.query(POOL[20:40])
    assert o.labels_used == 40
    try:
        o.query(POOL[40:60])
    except OracleViolation:
        pass
    else:
        raise AssertionError("the round budget must be a hard limit")
    o.assert_protocol_satisfied()


def test_oracle_rejects_a_pool_too_small_for_the_protocol():
    try:
        VirtualOracle(LABELS, np.arange(50), batch_size=20, n_rounds=10)
    except OracleViolation:
        pass
    else:
        raise AssertionError("a 50-target pool cannot support 200 acquisitions")


def test_oracle_does_not_expose_the_label_matrix():
    o = _oracle()
    public = [a for a in vars(o) if not a.startswith("_")]
    for name in public:
        v = getattr(o, name)
        assert not (isinstance(v, np.ndarray) and v.shape == LABELS.shape), \
            f"public attribute {name!r} exposes the full label matrix"
    assert not hasattr(o, "labels") and not hasattr(o, "delta")
    # remaining_candidates hands out indices only
    assert o.remaining_candidates().ndim == 1


def test_full_protocol_audit():
    o = _oracle()
    rounds_rng = np.random.default_rng(1)
    while o.rounds_used < o.n_rounds:
        o.query(rounds_rng.choice(o.remaining_candidates(), size=20, replace=False))
    a = o.audit()
    assert a["rounds_completed"] == 10
    assert a["labels_revealed"] == 200
    assert a["no_duplicate_labels"] and a["all_within_pool"] and a["budget_respected"]
    o.assert_protocol_satisfied()


def test_every_policy_returns_distinct_in_pool_indices():
    cands = POOL.copy()
    feats = rng.normal(size=(len(cands), 16))
    unc = rng.random(len(cands))
    preds = rng.normal(size=(len(cands), 40))
    labelled = np.arange(0, 100)
    for policy in A.POLICIES:
        pick = A.select_batch(policy, cands, preds, unc, labelled, batch_size=20,
                              feats=feats, labelled_feats=rng.normal(size=(30, 16)),
                              rng=np.random.default_rng(3))
        assert len(pick) == 20, f"{policy} returned {len(pick)}"
        assert len(set(pick.tolist())) == 20, f"{policy} returned duplicates"
        assert set(pick.tolist()).issubset(set(cands.tolist())), f"{policy} went out of pool"


def test_uncertainty_policy_actually_picks_the_uncertain():
    cands = np.arange(200, 300)
    unc = np.linspace(0, 1, len(cands))
    pick = A.select_batch("uncertainty", cands, np.zeros((len(cands), 5)), unc,
                          np.array([]), batch_size=20, feats=rng.normal(size=(100, 8)))
    assert set(pick.tolist()) == set(cands[-20:].tolist()), "should take the top-20 by uncertainty"


def test_select_batch_rejects_a_contaminated_pool():
    cands = POOL.copy()
    try:
        A.select_batch("random", cands, np.zeros((len(cands), 5)), rng.random(len(cands)),
                       previously_tested_genes=cands[:5], batch_size=20,
                       feats=rng.normal(size=(len(cands), 8)))
    except ValueError:
        pass
    else:
        raise AssertionError("a pool still holding tested targets must be refused")


def test_alc_auc():
    assert abs(A.alc_auc([0.5, 0.5, 0.5]) - 0.5) < 1e-12
    rising, falling = A.alc_auc([0.0, 0.5, 1.0]), A.alc_auc([1.0, 0.5, 0.0])
    assert abs(rising - falling) < 1e-12, "trapezoid is symmetric under reversal"
    assert A.alc_auc([0.1, 0.9]) > A.alc_auc([0.1, 0.2]), "a better curve must score higher"
    assert np.isnan(A.alc_auc([]))


def test_uncertainty_needs_two_members():
    try:
        E.per_target_uncertainty(rng.normal(size=(1, 10, 20)))
    except ValueError:
        pass
    else:
        raise AssertionError("one member cannot produce disagreement")


def test_feature_distance_uncertainty_is_monotone_in_distance():
    labelled = np.zeros((20, 8)); labelled[:, 0] = 1.0        # all point one way
    near = np.tile(np.array([1.0] + [0.0] * 7), (5, 1))
    far = np.tile(np.array([0.0, 1.0] + [0.0] * 6), (5, 1))
    u_near = E.feature_distance_uncertainty(near, labelled, k=5)
    u_far = E.feature_distance_uncertainty(far, labelled, k=5)
    assert u_far.mean() > u_near.mean(), "targets far from the labelled set must score higher"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"{len(fns)} checks passed")
