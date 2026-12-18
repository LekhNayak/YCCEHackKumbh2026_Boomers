"""Training loop, checkpointing and the experiment registry."""

from __future__ import annotations

import csv
import json
import os
import platform
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .model import GPCResidualLowRank, count_parameters


@dataclass
class TrainConfig:
    seed: int = 20261218
    hidden: int = 512
    n_blocks: int = 2
    dropout: float = 0.2
    n_components: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 400
    patience: int = 40
    grad_clip: float = 1.0
    loss: str = "huber"          # huber | mse
    huber_delta: float = 0.35    # ~ the per-gene scale of a real effect in this data
    amp: bool = False
    # Model selection criterion.  "pds" is the default for a measured reason: validation
    # Huber loss bottoms out around epoch 4 while validation PDS keeps climbing for tens
    # of epochs more (see docs/EXPERIMENT_LOG.md, v1 -> v2 diagnosis).  Because roughly
    # half of all targets are transcriptionally null, the loss is dominated by regressing
    # those rows onto the mean -- which is exactly the collapse the track penalises.
    # Selecting on loss therefore stops training just past the Perturbation-Mean baseline.
    select_on: str = "pds"       # pds | loss


def set_seed(seed: int) -> None:
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def detect_device() -> tuple[str, dict]:
    info = {"torch": torch.__version__, "platform": platform.platform(),
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        return "cuda", info
    info["gpu_name"] = "none (CPU fallback)"
    return "cpu", info


def _loss_fn(cfg: TrainConfig):
    if cfg.loss == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    if cfg.loss == "mse":
        return nn.MSELoss()
    raise ValueError(cfg.loss)


def train_model(feats: np.ndarray, delta: np.ndarray, target_col: np.ndarray,
                train_idx: np.ndarray, val_idx: np.ndarray,
                basis: np.ndarray, mean_profile: np.ndarray,
                cfg: TrainConfig, device: str = "cpu",
                checkpoint_path: str | None = None, verbose: bool = True):
    set_seed(cfg.seed)
    model = GPCResidualLowRank(feats.shape[1], basis, mean_profile,
                               cfg.hidden, cfg.n_blocks, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    crit = _loss_fn(cfg)

    to_t = lambda a, d=torch.float32: torch.as_tensor(a, dtype=d, device=device)
    Ftr, Ytr, Ctr = to_t(feats[train_idx]), to_t(delta[train_idx]), to_t(target_col[train_idx], torch.long)
    Fva, Yva, Cva = to_t(feats[val_idx]), to_t(delta[val_idx]), to_t(target_col[val_idx], torch.long)

    # Selection score: higher is better.  Negated loss, or validation PDS.
    if cfg.select_on == "pds":
        from .metrics import perturbation_discrimination_score
        true_val, tcol_val = delta[val_idx], target_col[val_idx]

        def score(pred_np):
            return perturbation_discrimination_score(pred_np, true_val, tcol_val)["pds"]
    elif cfg.select_on == "loss":
        score = None
    else:
        raise ValueError(cfg.select_on)

    history, best, best_epoch, bad = [], -float("inf"), -1, 0
    best_state = None
    t0 = time.time()
    g = torch.Generator().manual_seed(cfg.seed)

    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(train_idx), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Ftr[b], Ctr[b]), Ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += float(loss) * len(b)
        sched.step()

        model.eval()
        with torch.no_grad():
            out = model(Fva, Cva)
            val = float(crit(out, Yva))
            sel = -val if score is None else score(out.cpu().numpy())
        history.append({"epoch": epoch, "train_loss": tot / len(perm), "val_loss": val,
                        "val_selection_score": sel, "lr": sched.get_last_lr()[0]})
        if sel > best + 1e-6:
            best, best_epoch, bad = sel, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {epoch} (best epoch {best_epoch}, "
                          f"{cfg.select_on}={best:.6f})")
                break
        if verbose and epoch % 25 == 0:
            print(f"  epoch {epoch:4d}  train {tot/len(perm):.6f}  val_loss {val:.6f}  "
                  f"val_{cfg.select_on} {sel:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)            # best-model restoration
    runtime = time.time() - t0

    meta = {"best_epoch": best_epoch, "select_on": cfg.select_on,
            "best_selection_score": best,
            "best_val_loss": history[best_epoch]["val_loss"] if best_epoch >= 0 else None,
            "epochs_run": len(history),
            "train_seconds": round(runtime, 2), "n_parameters": count_parameters(model),
            "device": device, "config": asdict(cfg)}
    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                    "basis": basis, "mean_profile": mean_profile,
                    "n_features": feats.shape[1], "meta": meta}, checkpoint_path)
    return model, history, meta


def calibrate_dispersion(model, feats: np.ndarray, delta: np.ndarray, target_col: np.ndarray,
                         val_idx: np.ndarray, grid=(1.0, 1.25, 1.5, 1.75, 2.0),
                         device: str = "cpu", verbose: bool = True) -> float:
    """Pick the dispersion scale that maximises validation PDS, and set it on the model.

    Fitted on the VALIDATION split only -- it is a hyperparameter, so the internal test
    split stays a clean generalization estimate. Report test numbers alongside validation.
    """
    from .metrics import perturbation_discrimination_score as pds
    true, tcol = delta[val_idx], target_col[val_idx]
    best_a, best_s = 1.0, -1.0
    for a in grid:
        model.alpha.fill_(float(a))
        s = pds(model.predict_numpy(feats[val_idx], tcol, device=device), true, tcol)["pds"]
        if verbose:
            print(f"    alpha={a:.2f}  val PDS={s:.4f}")
        if s > best_s:
            best_a, best_s = float(a), s
    model.alpha.fill_(best_a)
    if verbose:
        print(f"  calibrated alpha={best_a:.2f} (val PDS={best_s:.4f})")
    return best_a


def load_model(checkpoint_path: str, device: str = "cpu") -> GPCResidualLowRank:
    """Reproducible inference-time loader."""
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    c = ck["config"]
    model = GPCResidualLowRank(ck["n_features"], ck["basis"], ck["mean_profile"],
                               c["hidden"], c["n_blocks"], c["dropout"]).to(device)
    # strict=False so checkpoints written before the alpha buffer existed still load; a
    # missing alpha then keeps its 1.0 default, i.e. the uncalibrated model.
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    if unexpected or [k for k in missing if k != "alpha"]:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.eval()
    return model


REGISTRY_COLUMNS = ["run_id", "model", "version", "cell_line", "seed", "dataset_fingerprint",
                    "split_seed", "n_train", "n_val", "train_loss", "val_loss",
                    "pds_cosine", "mae", "des_surrogate", "delta_pearson_degs",
                    "dispersion_ratio", "train_seconds", "n_parameters", "device",
                    "gpu", "checkpoint"]


def append_registry(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)
