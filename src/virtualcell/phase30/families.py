"""Phase 3.0 candidate families.

Every family is fitted against one `Geometry` built from observed rows only and
predicts in the full readout space. The kernel and neural defaults reproduce the
Phase 2.7 constants exactly, so a tuned setting is a one-parameter ablation
against the frozen baseline rather than a different implementation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.nn import functional as F
from xgboost import XGBRegressor

from ..challengers import Residual, reconstruct

FAMILIES = ("mlp", "kernel", "xgboost", "rrr", "pls")

# Phase 2.7 kernel constants, named. shrink scales the deviation from the
# observed mean and is the only addition; 1.0 is the frozen behaviour.
KERNEL = {"alpha": .5, "resp": .8, "power": 2., "lin": .6, "name_scale": 1.,
          "name_weights": (.30, .25, .45), "shrink": 1.}
# Phase 2.7 neural constants, named.
MLP = {"width": 128, "dropout": .2, "lr": .002, "weight_decay": .01, "epochs": 12,
       "batch": 64, "beta": .5, "loss": "huber", "cosine": .15, "magnitude": 0.,
       "rank_out": 32, "n_members": 3, "clip": 1.}


def kernel_block(g, q, p, ids=None):
    ids = g.ids if ids is None else ids
    block = np.zeros((len(q), len(ids)), dtype=np.float32)
    if p["resp"]:
        s = g.profile[q] @ g.profile[ids].T
        power = s*s if p["power"] == 2. else np.abs(s)**p["power"]
        block += p["resp"] * power * ((1.-p["lin"]) + p["lin"]*s)
    for weight, key in zip(p["name_weights"], g.keys):
        if weight:
            block += (p["name_scale"]*weight) * (key[q, None] == key[None, ids])
    return block


def set_dip(g, pred, q):
    good = g.cols[q] >= 0
    pred[np.flatnonzero(good), g.cols[q][good]] = g.dip
    return pred


class KernelFit:
    """Kernel ridge with a free intercept, solved once in the observed-row space."""
    name = "kernel"

    def __init__(self, g, p=None, seed=None, rows=None):
        self.g, self.p = g, dict(KERNEL, **(p or {}))
        # `rows` selects a subsample of observed rows, for bootstrap disagreement.
        self.rows = None if rows is None else np.asarray(rows, dtype=np.int64)
        self.ids = g.ids if self.rows is None else g.ids[self.rows]
        gram = kernel_block(g, self.ids, self.p, self.ids).astype(np.float64)
        gram.flat[::len(gram)+1] += self.p["alpha"]
        self.factor = cho_factor(gram, lower=True)
        b = cho_solve(self.factor, np.ones(len(gram)))
        self.intercept = b / b.sum()

    def predict(self, q):
        g = self.g
        block = kernel_block(g, q, self.p, self.ids).T.astype(np.float64)
        w = cho_solve(self.factor, block).T
        w += np.outer(1. - w.sum(1), self.intercept)
        pred = w.astype(np.float32) @ (g.y if self.rows is None else g.y[self.rows])
        if self.p["shrink"] != 1.:
            pred = g.mean + self.p["shrink"]*(pred - g.mean)
        return set_dip(g, pred.astype(np.float32, copy=False), q)


def train_member(g, p, seed):
    """Phase 2.7 training loop with the objective exposed. Defaults are identical."""
    torch.manual_seed(seed)
    x = torch.from_numpy(g.x[g.ids])
    coeff = g.coeff[:, :p["rank_out"]]
    scale = np.maximum(coeff.std(0), .01)
    target = torch.from_numpy(coeff / scale)
    model = Residual(x.shape[1], target.shape[1], p["width"], p["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p["epochs"])
             if p.get("schedule") == "cosine" else None)
    for _ in range(p["epochs"]):
        for b in torch.randperm(len(x)).split(p["batch"]):
            pred, truth = model(x[b]), target[b]
            if p["loss"] == "mae":
                loss = F.l1_loss(pred, truth)
            elif p["loss"] == "mse":
                loss = F.mse_loss(pred, truth)
            elif p["loss"] == "huber":
                loss = F.smooth_l1_loss(pred, truth, beta=p["beta"])
            else:
                raise ValueError(f"Unknown loss {p['loss']}")
            if p["cosine"]:
                loss = loss + p["cosine"] * (1. - F.cosine_similarity(pred, truth).mean())
            if p["magnitude"]:
                # Penalise systematic under-dispersion without rewarding sign errors.
                loss = loss + p["magnitude"] * (pred.norm(dim=1) - truth.norm(dim=1)
                                                ).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), p["clip"])
            opt.step()
        if sched is not None:
            sched.step()
    return model.eval()


class MlpFit:
    name = "mlp"

    def __init__(self, g, p=None, seed=20261218):
        self.g, self.p = g, dict(MLP, **(p or {}))
        # The basis can be narrower than the requested latent width on a small fold.
        self.p["rank_out"] = min(self.p["rank_out"], g.coeff.shape[1])
        seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(
            self.p["n_members"])]
        self.seeds = seeds
        self.members = [train_member(g, self.p, s) for s in seeds]
        self.scale = np.maximum(g.coeff[:, :self.p["rank_out"]].std(0), .01)

    def coefficients(self, q, dropout=False):
        x = torch.from_numpy(self.g.x[q])
        if dropout:
            # A served uncertainty must be reproducible, so the masks are seeded.
            torch.manual_seed(self.p.get("mc_seed", 4242))
        out = []
        for m in self.members:
            m.train(dropout)
            with torch.no_grad():
                out.append(m(x).numpy())
            m.eval()
        return np.stack(out) * self.scale

    def predict(self, q):
        return reconstruct(self.g, self.coefficients(q).mean(0), q)

    def member_predictions(self, q, dropout=False):
        return reconstruct(self.g, self.coefficients(q, dropout), q)


class TreeFit:
    name = "xgboost"

    def __init__(self, g, p=None, seed=87):
        self.g = g
        p = dict(p or {})
        self.rank_out = min(p.pop("rank_out", 32), g.coeff.shape[1])
        self.scale = np.maximum(g.coeff[:, :self.rank_out].std(0), .01)
        self.model = XGBRegressor(tree_method="hist", multi_strategy="multi_output_tree",
                                  device="cpu", objective="reg:squarederror", n_jobs=1,
                                  random_state=seed, **p)
        self.model.fit(g.x[g.ids], g.coeff[:, :self.rank_out] / self.scale)

    def predict(self, q):
        coeff = self.model.predict(self.g.x[q]).reshape(len(q), -1) * self.scale
        return reconstruct(self.g, coeff, q)


class RrrFit:
    """Reduced-rank regression: ridge onto the leading response components."""
    name = "rrr"

    def __init__(self, g, p=None, seed=None):
        p = dict(p or {})
        self.g = g
        self.rank_out = min(p.get("rank_out", 32), g.coeff.shape[1])
        self.model = Ridge(alpha=p.get("alpha", 10.), fit_intercept=True)
        self.model.fit(g.x[g.ids], g.coeff[:, :self.rank_out])

    def predict(self, q):
        return reconstruct(self.g, self.model.predict(self.g.x[q]).astype(np.float32), q)


class PlsFit:
    name = "pls"

    def __init__(self, g, p=None, seed=None):
        p = dict(p or {})
        self.g = g
        self.rank_out = min(p.get("rank_out", 32), g.coeff.shape[1])
        n = min(p.get("n_components", 12), g.x.shape[1], self.rank_out)
        self.model = PLSRegression(n_components=n, scale=False)
        self.model.fit(g.x[g.ids], g.coeff[:, :self.rank_out])

    def predict(self, q):
        coeff = self.model.predict(self.g.x[q]).reshape(len(q), -1).astype(np.float32)
        return reconstruct(self.g, coeff, q)


FITTERS = {"mlp": MlpFit, "kernel": KernelFit, "xgboost": TreeFit,
           "rrr": RrrFit, "pls": PlsFit}


def fit_family(name, g, params, seed):
    if name not in FITTERS:
        raise ValueError(f"Unknown family {name}")
    return FITTERS[name](g, params.get(name), seed)
