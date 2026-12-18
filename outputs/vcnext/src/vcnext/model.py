"""Transfer-anchored predictor for MED-01 Stage 1.

Structure (all terms fitted on observed recipient rows only):

    pred(q) = mean_obs
            + c * centered_donor_anchor(q)              # the SHARED component
            + kernel_ridge(residual after the anchor)(q) # the CONTEXT-SPECIFIC component
    pred[q, own transcript] = median observed self-knockdown dip

The split is deliberate and is the analysis this project is built around.  The Virtual Cell
Challenge 2026 organisers report that leading methods recovered the across-cell-line shared
component but not the cell-line-specific one; here the two are separate, named terms whose
contributions can be measured per target instead of being entangled inside one black box.

`c` is the centering coefficient of bioRxiv 10.64898/2026.10.20.760514v1, swept rather than
assumed.  It is a response-scale correction, not metric gaming, and it is ablated.

The composite kernel has three blocks:

  response  recipient-line readout-column similarity over observed rows (available for
            every target on the panel; this is the block a single-line model has)
  donor     cross-line response similarity from the paired screen (available only for
            targets screened in both lines; zero elsewhere, so the model degrades to the
            single-line model rather than breaking)
  name      gene-symbol prefix agreement.  A spelling heuristic, kept ONLY because the
            comparison baseline has it, always reported with its weight, and ablatable to
            zero with `name_weight=0`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def symbol_keys(names):
    return (np.array([s[:3] for s in names]), np.array([s[:4] for s in names]),
            np.array([re.sub(r"\d.*", "", s) for s in names]))


@dataclass
class KernelWeights:
    response: float = 0.8
    donor: float = 0.8
    name: float = 0.0
    alpha: float = 0.5
    centering: float = 1.0


class TransferGeometry:
    """Features and kernels over a set of *observed* recipient rows plus a donor prior.

    `obs` are row indices into the full recipient panel whose labels are visible.  Nothing
    outside `obs` contributes a label to any fitted quantity.
    """

    def __init__(self, obs, y, target_col, target_symbol, prior=None, rank: int = 32):
        obs = np.asarray(obs, dtype=np.int64)
        if y.ndim != 2 or len(obs) != len(y) or len(np.unique(obs)) != len(obs):
            raise ValueError("y must hold one finite row per unique observed index")
        if not np.isfinite(y).all() or len(y) < 8:
            raise ValueError("y must be finite and have at least 8 observed rows")
        self.obs, self.y = obs, y.astype(np.float32)
        self.cols, self.names = target_col, target_symbol
        self.prior = prior
        self.keys = symbol_keys(target_symbol)
        self.mean = self.y.mean(0)

        valid = self.cols[obs] >= 0
        self.dip = float(np.median(self.y[valid, self.cols[obs][valid]])) if valid.any() else 0.0

        # --- recipient readout-column view -------------------------------------------
        # x[g, i] = how gene g (as a READOUT) moved when observed target i was knocked
        # down.  A target's own column entry against its own row is blanked, otherwise the
        # feature would encode "this row is in the training set".
        n_t = len(self.cols)
        x = np.zeros((n_t, len(obs)), dtype=np.float32)
        good = self.cols >= 0
        x[good] = np.clip(self.y[:, self.cols[good]].T, -1.0, 1.0)
        x[obs, np.arange(len(obs))] = 0.0
        count = np.full(n_t, len(obs), dtype=np.float32)
        count[obs] -= 1.0
        mu = x.sum(1) / count
        x -= mu[:, None]
        x[obs, np.arange(len(obs))] = 0.0
        self.stats = np.column_stack([mu, x.std(1), np.abs(x).max(1), good.astype(np.float32)])
        self.response_profile = _unit(x)

        # --- recipient output eigenbasis (rank-32 head, per INFERENCE_HANDOFF §5.5) ----
        centred = self.y - self.mean
        k = int(min(rank, len(self.y) - 1, self.y.shape[1]))
        gram = centred @ centred.T
        vals, vecs = np.linalg.eigh(gram)
        self.eig = np.ascontiguousarray(vecs[:, ::-1][:, :k])
        self.basis = _unit(self.eig.T @ centred)
        self.coeff = centred @ self.basis.T
        self.pcs = x @ self.eig
        del x, gram, centred

        # --- donor anchor, calibrated per readout gene ---------------------------------
        # The donor line's responses live on the donor's own z-scale, so feeding them in
        # raw inflates the predicted magnitude and destroys MAE even while PDS improves.
        # Calibrate instead: for each readout gene j, regress the recipient's observed
        # deviation on the donor's aligned value at the same gene.  This is the
        # "transfer the effect, then calibrate it statistically across contexts" step the
        # 2026 Virtual Cell Challenge entries converged on, done per gene and fitted on
        # observed recipient rows only.  beta_j is ridge-shrunk, so a gene the donor does
        # not predict contributes ~0 rather than noise.
        if prior is not None:
            A = prior.aligned[obs]
            self.anchor_mean = A.mean(0)
            Ac = A - self.anchor_mean
            resid0 = self.y - self.mean
            num = (Ac * resid0).sum(0)
            den = (Ac * Ac).sum(0)
            lam = float(np.median(den[den > 0])) if (den > 0).any() else 1.0
            self.anchor_beta = (num / (den + lam)).astype(np.float32)
            self.anchor = (prior.aligned - self.anchor_mean) * self.anchor_beta
            self.anchor_audit = {
                "ridge_lambda": round(lam, 4),
                "beta_mean": round(float(self.anchor_beta.mean()), 5),
                "beta_abs_mean": round(float(np.abs(self.anchor_beta).mean()), 5),
                "beta_frac_positive": round(float((self.anchor_beta > 0).mean()), 4),
                "anchor_rownorm_mean": round(float(np.linalg.norm(self.anchor[obs], axis=1).mean()), 5),
                "recipient_rownorm_mean": round(float(np.linalg.norm(resid0, axis=1).mean()), 5),
            }
            del A, Ac, resid0
        else:
            self.anchor_mean = np.zeros_like(self.mean)
            self.anchor_beta = None
            self.anchor = None
            self.anchor_audit = {}

        self._cache = {}

    # ---------------------------------------------------------------- features
    def features(self, k: int = 32) -> np.ndarray:
        a = np.column_stack([self.pcs[:, :k], self.stats])
        if self.prior is not None:
            a = np.column_stack([a, self.prior.profile[:, :16],
                                 self.prior.strength[:, None],
                                 self.prior.have.astype(np.float32)[:, None]])
        ref = a[self.obs]
        return np.clip((a - ref.mean(0)) / np.maximum(ref.std(0), 1e-5), -5, 5).astype(np.float32)

    # ---------------------------------------------------------------- kernels
    def kernel(self, q, w: KernelWeights, obs=None) -> np.ndarray:
        obs = self.obs if obs is None else obs
        block = np.zeros((len(q), len(obs)), dtype=np.float32)
        if w.response:
            s = self.response_profile[q] @ self.response_profile[obs].T
            block += w.response * (s * s) * (0.4 + 0.6 * s)
        if w.donor and self.prior is not None:
            block += w.donor * self.prior.kernel(q, obs)
        if w.name:
            for weight, key in zip((0.30, 0.25, 0.45), self.keys):
                block += w.name * weight * (key[q, None] == key[None, obs])
        return block

    # ---------------------------------------------------------------- prediction
    def predict(self, q, w: KernelWeights) -> np.ndarray:
        q = np.asarray(q, dtype=np.int64)
        key = (w.response, w.donor, w.name, w.alpha, w.centering)
        if key not in self._cache:
            gram = self.kernel(self.obs, w).astype(np.float64)
            gram.flat[:: len(gram) + 1] += w.alpha
            # The response block's (s*s)*(0.4+0.6*s) shaping is not guaranteed PSD, so
            # escalate the jitter rather than crash. The jitter actually used is recorded.
            jitter, factor = 0.0, None
            for extra in (0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
                try:
                    g2 = gram.copy()
                    g2.flat[:: len(g2) + 1] += extra
                    factor = cho_factor(g2, lower=True)
                    jitter = extra
                    break
                except Exception:
                    continue
            if factor is None:
                raise np.linalg.LinAlgError("kernel Gram not factorisable at any jitter")
            self.last_jitter = jitter
            b = cho_solve(factor, np.ones(len(gram)))
            # target of the ridge is the residual left after the shared anchor
            if self.anchor is not None and w.centering:
                resid = self.y - self.mean - w.centering * self.anchor[self.obs]
            else:
                resid = self.y - self.mean
            self._cache[key] = (factor, b / b.sum(), resid.astype(np.float32))
        factor, b, resid = self._cache[key]

        wq = cho_solve(factor, self.kernel(q, w).T.astype(np.float64)).T
        wq += np.outer(1.0 - wq.sum(1), b)                 # free intercept
        pred = self.mean + wq.astype(np.float32) @ resid
        if self.anchor is not None and w.centering:
            pred = pred + w.centering * self.anchor[q]
        good = self.cols[q] >= 0
        pred[good, self.cols[q][good]] = self.dip
        return pred

    def posterior_variance(self, q, w: KernelWeights) -> np.ndarray:
        """Epistemic uncertainty: the GP predictive variance of the kernel ridge,

            var(q) = k(q, q) - k_q (K + aI)^-1 k_q^T

        This is what "uncertainty sampling" is supposed to mean.  It depends only on where
        the query sits relative to the labelled set and carries no information about how
        large the response will be -- which is exactly why it is the right contrast for
        the budget phase transition.  A magnitude-based stand-in would smuggle effect size
        into the policy and make the comparison against an effect-size-aware policy
        meaningless, so it is kept as a separately named ablation instead.

        The kernel diagonal is available in closed form, which keeps this O(n) rather than
        rebuilding the kernel once per query: the response and donor profiles are unit-norm
        (or exactly zero where the gene has no measured column / no donor row), and the
        three symbol-prefix blocks always match themselves and sum to 1.
        """
        q = np.asarray(q, dtype=np.int64)
        self.predict(q[:1], w)                       # populate the factorisation cache
        key = (w.response, w.donor, w.name, w.alpha, w.centering)
        factor = self._cache[key][0]
        kq = self.kernel(q, w).astype(np.float64)
        sr = (self.response_profile[q] * self.response_profile[q]).sum(1).astype(np.float64)
        kqq = w.response * (sr * sr) * (0.4 + 0.6 * sr)
        if w.donor and self.prior is not None:
            sd = (self.prior.profile[q] * self.prior.profile[q]).sum(1).astype(np.float64)
            kqq = kqq + w.donor * (sd * sd) * self.prior.have[q]
        if w.name:
            kqq = kqq + w.name * (0.30 + 0.25 + 0.45)
        v = cho_solve(factor, kq.T)
        return np.maximum(kqq - np.einsum("ij,ji->i", kq, v), 0.0).astype(np.float32)

    def components(self, q, w: KernelWeights) -> dict:
        """Shared (anchor) vs context-specific (ridge) decomposition, per target."""
        q = np.asarray(q, dtype=np.int64)
        full = self.predict(q, w)
        shared = (w.centering * self.anchor[q]) if (self.anchor is not None and w.centering) \
            else np.zeros_like(full)
        specific = full - self.mean - shared
        return {"pred": full, "shared": shared, "specific": specific,
                "shared_norm": np.linalg.norm(shared, axis=1),
                "specific_norm": np.linalg.norm(specific, axis=1)}

    def baseline_mean(self, q) -> np.ndarray:
        return np.broadcast_to(self.mean, (len(q), len(self.mean))).copy()
