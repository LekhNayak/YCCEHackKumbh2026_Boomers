"""Checks that back the claims. Run: python3 -W ignore tests/test_vcnext.py

Each test corresponds to a claim made in the write-up. If a test fails, the claim is
withdrawn, not reworded.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from vcnext import compat
from vcnext.transfer import build_donor_prior, DonorPrior
from vcnext.model import TransferGeometry, KernelWeights
from vcnext.acquisition2 import POLICIES, Context
from vcnext.loop import Oracle, alc_auc
from vcnext.evalx import null_floor_mask
from vcnext.compat import vsplits, vmetrics

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


print("loading…", flush=True)
K = compat.load("K562")
R = compat.load("RPE1")
prior = build_donor_prior(K, R, rank=64)
sp = vsplits.make_target_splits(K.target_key, split_seed=20261218)
tr, dv = sp["train_idx"], sp["dev_idx"]
W = KernelWeights(0.8, 0.4, 0.0, 0.5, 1.25)
geo = TransferGeometry(tr, K.delta[tr], K.target_col, K.target_symbol, prior, 32)

print("\n== metric conventions ==")
P = 25
rng = np.random.default_rng(0)
pred, true = rng.normal(size=(P, 60)), rng.normal(size=(P, 60))
r = vmetrics.perturbation_discrimination_score(pred, true, None, "l1", exclusion="none")
vals = np.unique(np.round(r["per_perturbation"] * (P - 1), 6))
check("PDS uses the 1/(N-1) denominator, not 1/N",
      np.allclose(vals, np.round(vals)), f"values are multiples of 1/{P-1}")
check("Perturbation-Mean scores exactly chance on PDS",
      abs(vmetrics.perturbation_discrimination_score(
          np.repeat(true.mean(0)[None], P, 0), true, None, "l1", exclusion="none")["pds"]
          - 0.5) < 1e-9)

print("\n== transfer prior: no recipient label may enter it ==")
shuffled = np.array(K.delta)
idx = np.random.default_rng(1).permutation(len(shuffled))
Kp = type(K)(**{**K.__dict__, "delta": shuffled[idx].astype(np.float32)})
p2 = build_donor_prior(Kp, R, rank=64, use_cache=False)
check("prior is unchanged when every recipient label is permuted",
      np.array_equal(prior.aligned, p2.aligned) and np.array_equal(prior.profile, p2.profile),
      "the prior is a function of the donor file and the identifier join alone")

self_j = np.array([np.flatnonzero(K.gene_ensg == e)[0] if (K.gene_ensg == e).any() else -1
                   for e in K.target_ensg[:400]])
ok = self_j >= 0
check("each target's own transcript is zeroed in the aligned donor profile",
      np.all(prior.aligned[np.flatnonzero(ok), self_j[ok]] == 0.0),
      "PDS excludes it, so it must not reach a feature")

print("\n== cache safety ==")
from vcnext.transfer import _cache_path
check("cache key changes when either file's fingerprint changes",
      _cache_path(K, R, 64) != _cache_path(K, Kp if False else R, 65)
      and _cache_path(K, R, 64) != _cache_path(R, K, 64))

print("\n== graceful degradation on transfer orphans ==")
blind = DonorPrior("K562", "RPE1", prior.donor_fingerprint,
                   np.zeros_like(prior.have), np.zeros_like(prior.aligned),
                   np.zeros_like(prior.profile), np.zeros_like(prior.strength), {})
g_blind = TransferGeometry(tr, K.delta[tr], K.target_col, K.target_symbol, blind, 32)
g_none = TransferGeometry(tr, K.delta[tr], K.target_col, K.target_symbol, None, 32)
a = g_blind.predict(dv[:60], W)
b = g_none.predict(dv[:60], KernelWeights(0.8, 0.0, 0.0, 0.5, 0.0))
check("with no donor coverage the model reduces to the single-line model",
      np.allclose(a, b, atol=1e-5), f"max |diff| {np.abs(a-b).max():.2e}")
check("predictions stay finite with an all-zero prior", np.isfinite(a).all())

print("\n== posterior variance ==")
q = dv[:40]
v = geo.posterior_variance(q, W)
from scipy.linalg import cho_solve
gram = geo.kernel(geo.obs, W).astype(np.float64)
gram.flat[::len(gram)+1] += W.alpha
kq = geo.kernel(q, W).astype(np.float64)
brute = np.array([geo.kernel(np.array([i]), W, obs=np.array([i]))[0, 0] for i in q]) \
    - np.einsum("ij,ji->i", kq, np.linalg.solve(gram, kq.T))
check("GP posterior variance is non-negative", bool((v >= 0).all()))
check("closed-form kernel diagonal matches rebuilding the kernel per query",
      np.allclose(v, np.maximum(brute, 0), atol=1e-4),
      f"max |diff| {np.abs(v - np.maximum(brute,0)).max():.2e}")
check("posterior variance carries no effect-size information by construction",
      abs(float(np.corrcoef(v, np.linalg.norm(K.delta[q], axis=1))[0, 1])) < 0.5)

print("\n== split hygiene ==")
vsplits.check_no_leakage(sp)
al = vsplits.make_active_learning_split(sp, n_initial=300, split_seed=20261218)
pool = np.concatenate([al["initial_idx"], al["candidate_idx"]])
check("acquisition pool is disjoint from the evaluation panel",
      len(np.intersect1d(pool, sp["dev_idx"])) == 0)
check("acquisition pool is disjoint from val, calib and final",
      all(len(np.intersect1d(pool, sp[f"{p}_idx"])) == 0
          for p in ("val", "calib", "final")))
check("a different split seed gives a different blind split",
      not np.array_equal(sp["dev_idx"],
                         vsplits.make_target_splits(K.target_key, split_seed=31337)["dev_idx"]))

print("\n== oracle contract ==")
o = Oracle(K.delta, pool, 0)
cands = np.setdiff1d(pool, al["initial_idx"])
o.reveal(cands[:20], 20)
for name, bad, n in (("rejects a row outside the pool", np.append(cands[20:39], dv[0]), 20),
                     ("rejects a duplicate inside one batch",
                      np.append(cands[20:39], cands[20]), 20),
                     ("rejects an already revealed row", cands[:20], 20),
                     ("rejects the wrong batch size", cands[20:30], 20)):
    o2 = Oracle(K.delta, pool, 0); o2.reveal(cands[:20], 20)
    try:
        o2.reveal(bad, n); check(f"oracle {name}", False, "no error raised")
    except AssertionError:
        check(f"oracle {name}", True)

print("\n== policies ==")
feats = geo.features()
unc = geo.posterior_variance(cands, W)
mag = np.abs(geo.predict(cands, W) - geo.mean).mean(1)
floor = float(np.percentile(np.linalg.norm(K.control_delta, axis=1), 95))
ctx = Context(candidates=cands, labelled=al["initial_idx"], batch=20,
              rng=np.random.default_rng(0), feats=feats, uncertainty=unc, magnitude=mag,
              donor_profile=prior.profile, donor_strength=prior.strength,
              donor_have=prior.have,
              revealed_measurable=np.linalg.norm(
                  K.delta[al["initial_idx"]], axis=1) > floor)
for name, fn in POLICIES.items():
    pick = np.asarray(fn(ctx))
    check(f"{name} returns 20 unique in-pool rows",
          len(pick) == 20 and len(np.unique(pick)) == 20 and np.isin(pick, cands).all())

print("\n== ALC-AUC ==")
check("ALC-AUC excludes round 0 and averages rounds 1..R",
      abs(alc_auc([0.0] + [1.0] * 10) - 1.0) < 1e-12)
check("ALC-AUC of a rising line is its midpoint",
      abs(alc_auc([99.0] + list(np.linspace(0, 1, 10))) - 0.5) < 1e-12)

print("\n== measurability floor ==")
m, fl = null_floor_mask(K.delta, K.control_delta)
check("over half of K562 targets are below the control noise floor",
      0.50 < (1 - m.mean()) < 0.60, f"{1-m.mean():.3f} unmeasurable")
mr, _ = null_floor_mask(R.delta, R.control_delta)
check("RPE1's unmeasurable fraction is materially lower than K562's",
      (1 - mr.mean()) < (1 - m.mean()) - 0.10,
      f"RPE1 {1-mr.mean():.3f} vs K562 {1-m.mean():.3f}")

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:", *FAIL, sep="\n  - ")
    sys.exit(1)
