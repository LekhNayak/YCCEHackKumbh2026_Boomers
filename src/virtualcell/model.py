"""Gene-Prior-Conditioned Residual Low-Rank Predictor (GPC-RLR), v1.

Design follows the audit rather than fashion.  Three measured facts drive it:

1. The target's own transcript drops in 90.9% of K562 targets (median -0.71) while a
   random gene sits at 0.00.  That dip is the single most reliable target-specific
   signal in the data, so it gets its own scalar head instead of having to be
   reconstructed out of an 8563-way output layer.
2. The delta matrix is only moderately low-rank (128 PCs ~ 60% of variance), so the
   downstream response is predicted as coefficients over a 128-dim PCA basis fitted
   on training rows.  That is ~1000x fewer output parameters than a dense head and it
   regularizes toward the subspace the biology actually occupies.
3. Roughly half of all targets produce no response above control noise, so the
   network predicts a *residual* on top of the training perturbation mean and is
   trained with Huber loss -- squared error on this data is dominated by a handful of
   extreme genes (max +19.6).

    prediction = mean_profile + basis @ coeff(features) + dip(features) * onehot(target)

Everything the network sees about a target is a frozen prior (features.py), so an
unseen target gene is handled by construction.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class GPCResidualLowRank(nn.Module):
    def __init__(self, n_features: int, basis: np.ndarray, mean_profile: np.ndarray,
                 hidden: int = 512, n_blocks: int = 2, dropout: float = 0.2):
        super().__init__()
        n_genes, k = basis.shape
        self.n_genes, self.k = n_genes, k
        self.register_buffer("basis", torch.as_tensor(basis, dtype=torch.float32))
        self.register_buffer("mean_profile", torch.as_tensor(mean_profile, dtype=torch.float32))
        # Post-hoc dispersion calibration, fitted after training (train.calibrate_dispersion).
        # 1.0 is the identity, so training and any uncalibrated model are unaffected.
        # Justification: the trained model is measurably UNDER-dispersed against ground truth
        # (K562 1.64 vs 3.27, RPE1 0.86 vs 1.77), a known shrinkage bias of regressing a
        # mostly-null target set onto its mean. Scaling the module response corrects it.
        self.register_buffer("alpha", torch.tensor(1.0, dtype=torch.float32))

        self.stem = nn.Sequential(nn.Linear(n_features, hidden), nn.LayerNorm(hidden),
                                  nn.GELU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden, hidden))
            for _ in range(n_blocks))
        self.norm = nn.LayerNorm(hidden)
        self.coeff_head = nn.Linear(hidden, k)
        self.dip_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.coeff_head.weight); nn.init.zeros_(self.coeff_head.bias)
        nn.init.zeros_(self.dip_head.weight); nn.init.zeros_(self.dip_head.bias)

    def forward(self, feats: torch.Tensor, target_col: torch.Tensor) -> torch.Tensor:
        h = self.stem(feats)
        for blk in self.blocks:
            h = h + blk(h)
        h = self.norm(h)

        out = self.mean_profile.unsqueeze(0) + self.alpha * (self.coeff_head(h) @ self.basis.T)
        dip = self.dip_head(h).squeeze(-1)
        ok = target_col >= 0
        if ok.any():
            rows = torch.nonzero(ok, as_tuple=True)[0]
            out = out.clone()
            out[rows, target_col[rows]] = dip[rows]
        return out

    @torch.no_grad()
    def predict_numpy(self, feats: np.ndarray, target_col: np.ndarray,
                      device: str = "cpu", batch: int = 256) -> np.ndarray:
        self.eval()
        expected = self.stem[0].in_features
        if feats.shape[1] != expected:
            raise ValueError(
                f"feature dimension mismatch: model expects {expected} features, got "
                f"{feats.shape[1]}. Rebuild features with the same n_components as the "
                f"checkpoint (basis k={self.k}), e.g. "
                f"build_features(..., n_components={self.k}).")
        chunks = []
        for i in range(0, len(feats), batch):
            f = torch.as_tensor(feats[i:i + batch], dtype=torch.float32, device=device)
            t = torch.as_tensor(target_col[i:i + batch], dtype=torch.long, device=device)
            chunks.append(self(f, t).cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
