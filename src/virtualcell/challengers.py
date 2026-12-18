"""Phase 2.5 predictors. All label inputs are compact matrices of observed rows."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
import torch
from torch import nn
from torch.nn import functional as F

from .baselines import RidgeLinearBaseline


def normalise(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def symbol_keys(names):
    # A cheap, fallible name prior. Grouped validation checks reliance on this.
    return (np.array([s[:3] for s in names]), np.array([s[:4] for s in names]),
            np.array([re.sub(r'\d.*', '', s) for s in names]))


def grouped_holdout(ids, names, seed):
    """Block shared prefixes AND stems, including transitive matches."""
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in symbol_keys(names):
        seen = {}
        for i in ids:
            parent[root(i)] = root(seen.setdefault(keys[i], i))
    groups = {}
    for i in ids:
        groups.setdefault(root(i), []).append(i)
    blocks = list(groups.values())
    if len(blocks) < 2:
        raise ValueError("Only one symbol group")
    order = np.random.default_rng(seed).permutation(len(blocks))
    held = []
    for j in order[:-1]:
        held.extend(blocks[j])
        if len(held) >= len(ids) // 4:
            break
    return np.setdiff1d(ids, held), np.array(held)


class Geometry:
    """Build features over measured readout columns, using only observed rows."""
    def __init__(self, ids, y, cols, names, max_rank=32):
        if (y.ndim != 2 or len(ids) != len(y) or len(np.unique(ids)) != len(ids)
                or not np.isfinite(y).all() or len(y) < 4):
            raise ValueError("Expected finite labels for exactly the unique observed rows")
        self.ids, self.y, self.cols = ids, y, cols
        self.names = names
        self.keys = symbol_keys(names)
        self.mean = y.mean(0)
        valid = cols[ids] >= 0
        self.dip = (np.median(y[valid, cols[ids][valid]]) if valid.any() else 0.)
        # Remove each observed target's own transcript before constructing
        # readout features. It would otherwise mark training membership.
        x = np.zeros((len(cols), len(ids)), dtype=np.float32)
        good = cols >= 0
        x[good] = np.clip(y[:, cols[good]].T, -1., 1.)
        x[ids, np.arange(len(ids))] = 0
        count = np.full(len(cols), len(ids), dtype=np.float32)
        count[ids] -= 1
        mu = x.sum(1) / count
        x -= mu[:, None]
        x[ids, np.arange(len(ids))] = 0
        self.stats = np.column_stack([mu, x.std(1), np.abs(x).max(1), good])
        self.profile = normalise(x)
        self.kernel_cache = {}
        centred = y - self.mean
        k = min(max_rank, len(y) - 1, y.shape[1])
        vals, eig = eigh(centred @ centred.T, subset_by_index=[len(y)-k, len(y)-1])
        self.eig = eig[:, ::-1].copy()
        self.basis = normalise(self.eig.T @ centred)
        self.coeff = centred @ self.basis.T
        self.pcs = x @ self.eig
        self.x = self.features()

    def features(self, k=32, stats=True):
        a = self.pcs[:, :k]
        if stats:
            a = np.column_stack([a, self.stats])
        ref = a[self.ids]
        return np.clip((a - ref.mean(0)) / np.maximum(ref.std(0), 1e-5), -5, 5)

    def kernel(self, q, mode="both"):
        block = np.zeros((len(q), len(self.ids)), dtype=np.float32)
        if mode != "name":
            s = self.profile[q] @ self.profile[self.ids].T
            block += .8 * (s*s) * (.4 + .6*s)
        if mode != "response":
            for weight, key in zip((.30, .25, .45), self.keys):
                block += weight * (key[q, None] == key[None, self.ids])
        return block

    def kernel_predict(self, q, mode="both", alpha=.5):
        """Kernel ridge with a free intercept, solved in the smaller row space."""
        key = (mode, alpha)
        if key not in self.kernel_cache:
            gram = self.kernel(self.ids, mode).astype(np.float64)
            gram.flat[::len(gram)+1] += alpha
            factor = cho_factor(gram, lower=True)
            b = cho_solve(factor, np.ones(len(gram)))
            self.kernel_cache[key] = (factor, b / b.sum())
        factor, b = self.kernel_cache[key]
        w = cho_solve(factor, self.kernel(q, mode).T.astype(np.float64)).T
        w += np.outer(1. - w.sum(1), b)
        pred = w.astype(np.float32) @ self.y
        good = self.cols[q] >= 0
        pred[good, self.cols[q][good]] = self.dip
        return pred

    def coverage(self, q):
        near = (self.profile[q] @ self.profile[self.ids].T).max(1)
        match = np.zeros(len(q), dtype=bool)
        for key in self.keys:
            match |= np.isin(key[q], key[self.ids])
        return 1. - near, match


class Residual(nn.Module):
    def __init__(self, n_in, k, width=128, dropout=.2):
        super().__init__()
        self.first = nn.Sequential(nn.Linear(n_in, width), nn.LayerNorm(width), nn.GELU())
        self.block = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, width),
                                   nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(width, k)

    def forward(self, x):
        h = self.first(x)
        return self.head(h + self.block(h))


def train_member(g, seed, epochs, cosine=.15):
    """Compact GPC variant. Fit robust effect and direction losses in PCA space."""
    torch.manual_seed(seed)
    x = torch.from_numpy(g.x[g.ids])
    coeff = g.coeff[:, :32]
    scale = np.maximum(coeff.std(0), .01)
    target = torch.from_numpy(coeff / scale)
    model = Residual(x.shape[1], target.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for _ in range(epochs):
        for b in torch.randperm(len(x)).split(64):
            pred = model(x[b])
            truth = target[b]
            loss = F.smooth_l1_loss(pred, truth, beta=.5)
            if cosine:
                loss = loss + cosine * (1. - F.cosine_similarity(pred, truth).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    model.eval()
    return model


def deep_coefficients(g, members, q):
    x = torch.from_numpy(g.x[q])
    with torch.no_grad():
        z = np.stack([m(x).numpy() for m in members])
    return z * np.maximum(g.coeff[:, :32].std(0), .01)


def reconstruct(g, coeff, q):
    pred = coeff @ g.basis[:coeff.shape[-1]] + g.mean
    good = g.cols[q] >= 0
    pred[..., np.flatnonzero(good), g.cols[q][good]] = g.dip
    return pred


# All replay policies use the same frozen recipe, even when refitting each round.
# Each pair of weights multiplies the neural and kernel deviations from the mean.
RECIPES = {"deep": (1., 0.), "kernel": (0., 1.), "blend": (.5, .5),
           "kernel_heavy": (.25, .75), "shrunk_blend": (.25, .5),
           "shrunk_deep": (.65, 0.), "shrunk_kernel": (0., .65)}
RISK_FEATURES = ("deep_sd", "relative_sd", "distance", "symbol_match",
                 "model_gap", "predicted_magnitude", "noise_adjusted")


@dataclass
class Prediction:
    pred: np.ndarray
    risk: np.ndarray
    single: np.ndarray | None = None


class Predictor:
    def __init__(self, g, seeds, epochs):
        self.g = g
        self.members = [train_member(g, seed, epochs) for seed in seeds]
        self.ridge = RidgeLinearBaseline().fit(g.x[g.ids], g.y)

    def components(self, q):
        coeff = deep_coefficients(self.g, self.members, q)
        deep = reconstruct(self.g, coeff.mean(0), q)
        kernel = self.g.kernel_predict(q)
        return deep, kernel, coeff

    def mix(self, deep, kernel, recipe):
        a, b = RECIPES[recipe]
        return a*deep + b*kernel + (1.-a-b)*self.g.mean

    def predict(self, q, recipe, floor, single=False):
        g = self.g
        deep, kernel, coeff = self.components(q)
        pred = self.mix(deep, kernel, recipe)
        # Bound the memory overhead of member disagreement on the CPU.
        spreads = []
        for start in range(0, len(q), 64):
            sub = slice(start, start + 64)
            sd = reconstruct(g, coeff[:, sub], q[sub]).std(0, ddof=1)
            spreads.append(np.column_stack([sd.mean(1), (sd / floor).mean(1),
                                            np.maximum(sd - floor, 0.).mean(1)]))
        raw, relative, adjusted = np.vstack(spreads).T
        distance, matched = g.coverage(q)
        risk = np.column_stack([raw, relative, distance, matched,
                                np.abs(deep-kernel).mean(1), np.abs(pred-g.mean).mean(1),
                                adjusted])
        return Prediction(pred, risk, reconstruct(g, coeff[0], q) if single else None)

    def candidates(self, q):
        deep, kernel, _ = self.components(q)
        yield "mean", np.broadcast_to(self.g.mean, deep.shape)
        yield "ridge", self.ridge.predict(self.g.x[q])
        for recipe in RECIPES:
            yield recipe, self.mix(deep, kernel, recipe)

