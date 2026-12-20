"""Train and apply the forecasting backbones."""

from __future__ import annotations

import copy
import time
from typing import Any, Optional

import numpy as np
import torch

from src.data import Prepared
from src.models.itransformer import SiteFn, _Forecaster, build_forecaster
from src.utils import set_seed


@torch.inference_mode()
def predict(model: _Forecaster, prep: Prepared, idx: np.ndarray, device: torch.device,
            scale: float, batch: int = 2048, site_fn: Optional[SiteFn] = None) -> np.ndarray:
    """Forecast in decimal volatility units for the given origins.

    Args:
        model: A forecaster in eval mode.
        prep: The prepared dataset.
        idx: Forecast-origin row indices.
        device: Torch device.
        scale: Target scale used in training (100 = percentage points).
        batch: Batch size.
        site_fn: Optional site callback applied in every batch.

    Returns:
        Forecasts of shape [len(idx), N] in decimal units.
    """
    model.eval()
    x_all = prep.windows(idx)
    out = []
    for start in range(0, len(idx), batch):
        x = x_all[start:start + batch].to(device)
        out.append((model(x, site_fn) / scale).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def train_forecaster(kind: str, seed: int, prep: Prepared, cfg: dict[str, Any],
                     scale: float, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one forecaster with early stopping on validation RMSE.

    Args:
        kind: "itransformer" or "mlp".
        seed: Random seed.
        prep: The prepared dataset.
        cfg: The ``forecaster`` configuration block.
        scale: Target scale (100 = percentage points).
        device: Torch device.

    Returns:
        A tuple of (checkpoint dictionary, training information).
    """
    set_seed(seed)
    model = build_forecaster(kind, prep.lookback, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr, va = prep.origins["train"], prep.origins["val"]
    x_tr, y_tr = prep.windows(tr).to(device), torch.from_numpy(prep.targets[tr] * scale).float().to(device)
    x_va, y_va = prep.windows(va).to(device), torch.from_numpy(prep.targets[va] * scale).float().to(device)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = float("inf"), None, 0, []
    started = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(tr), generator=gen).to(device)
        total = 0.0
        for start in range(0, len(tr), cfg["batch_size"]):
            b = perm[start:start + cfg["batch_size"]]
            loss = torch.mean((model(x_tr[b]) - y_tr[b]) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite forecaster loss at epoch {epoch}.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.inference_mode():
            preds = torch.cat([model(x_va[s:s + 2048]) for s in range(0, len(va), 2048)])
            val_rmse = torch.sqrt(torch.mean((preds - y_va) ** 2)).item()
        history.append({"epoch": epoch, "train_mse": total / len(tr), "val_rmse": val_rmse})
        if val_rmse < best - cfg["min_delta"]:
            best, best_state, bad = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    ckpt = {"state_dict": {k: v.cpu() for k, v in best_state.items()}, "kind": kind,
            "seed": seed, "model_cfg": {**{k: cfg[k] for k in ("d_model", "n_blocks", "n_heads", "d_ff", "dropout")},
                                         "head": cfg.get("head", "softplus")},
            "lookback": prep.lookback, "scale": scale}
    info = {"kind": kind, "seed": seed, "best_val_rmse_scaled": best, "epochs_run": len(history),
            "n_params": sum(p.numel() for p in model.parameters()),
            "train_seconds": time.time() - started, "history": history,
            "lr": cfg["lr"], "weight_decay": cfg["weight_decay"], "dropout": cfg["dropout"]}
    return ckpt, info


def load_forecaster(path: str, device: torch.device) -> tuple[_Forecaster, dict[str, Any]]:
    """Load a frozen forecaster in eval mode with gradients disabled."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_forecaster(ckpt["kind"], ckpt["lookback"], ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    model.requires_grad_(False)
    return model.to(device).eval(), ckpt
