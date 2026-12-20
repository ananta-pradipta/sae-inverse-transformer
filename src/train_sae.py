"""Train sparse and dense autoencoders on cached activations and score them."""

from __future__ import annotations

import copy
from typing import Any, Optional

import numpy as np
import torch

from src.models.sae import TopKSAE
from src.utils import set_seed


def train_sae(train_rows: np.ndarray, val_rows: np.ndarray, n_latents: int, k: Optional[int],
              cfg: dict[str, Any], seed: int, device: torch.device) -> tuple[TopKSAE, dict[str, Any]]:
    """Train one autoencoder with early stopping on validation reconstruction.

    Args:
        train_rows: Training activation rows, shape [n, d].
        val_rows: Validation activation rows, shape [m, d].
        n_latents: Dictionary size.
        k: Top-K sparsity; None trains the dense control.
        cfg: The ``sae`` configuration block.
        seed: Autoencoder seed.
        device: Torch device.

    Returns:
        A tuple of (trained model on CPU in eval mode, training information).
    """
    set_seed(seed)
    x_tr = torch.from_numpy(train_rows).float().to(device)
    x_va = torch.from_numpy(val_rows).float().to(device)
    sae = TopKSAE(x_tr.shape[1], n_latents, k, init_mean=x_tr.mean(dim=0)).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = float("inf"), None, 0, []
    aux_k, aux_coef = cfg.get("aux_k"), float(cfg.get("aux_coef", 1.0 / 32.0))
    dead = torch.zeros(n_latents, dtype=torch.bool, device=device)
    for epoch in range(cfg["epochs"]):
        sae.train()
        perm = torch.randperm(x_tr.shape[0], generator=gen).to(device)
        total = 0.0
        fired = torch.zeros(n_latents, dtype=torch.bool, device=device)
        for start in range(0, x_tr.shape[0], cfg["batch_size"]):
            h = x_tr[perm[start:start + cfg["batch_size"]]]
            h_hat, z = sae(h)
            loss = torch.mean((h - h_hat) ** 2)
            fired |= (z > 0).any(dim=0)
            if aux_k and k is not None and dead.any():
                # Auxiliary loss after Gao et al. (2025): dead latents model the residual.
                pre = sae.pre_activation(h) * dead
                vals, idx = torch.topk(pre, min(aux_k, int(dead.sum())), dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, idx, vals)
                resid = (h - h_hat).detach()
                aux = torch.mean((resid - torch.nn.functional.linear(z_aux, sae.W_d)) ** 2)
                loss = loss + aux_coef * aux
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite autoencoder loss at epoch {epoch}.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sae.normalize_decoder()
            total += torch.mean((h - h_hat) ** 2).item() * h.shape[0]
        dead = ~fired  # a latent is dead if it was inactive for the whole epoch
        sae.eval()
        with torch.inference_mode():
            row_err = sum(
                torch.mean((x_va[s:s + 8192] - sae(x_va[s:s + 8192])[0]) ** 2, dim=1).sum().item()
                for s in range(0, x_va.shape[0], 8192)
            )
            val_mse = row_err / x_va.shape[0]
        history.append({"epoch": epoch, "train_mse": total / x_tr.shape[0], "val_mse": val_mse})
        if val_mse < best:
            best, best_state, bad = val_mse, copy.deepcopy(sae.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    sae.load_state_dict(best_state)
    sae.requires_grad_(False)
    info = {"k": k, "n_latents": n_latents, "seed": seed, "best_val_mse": best,
            "epochs_run": len(history), "history": history}
    return sae.cpu().eval(), info


def save_sae(sae: TopKSAE, info: dict[str, Any], path: str) -> None:
    """Save an autoencoder checkpoint with its training information."""
    torch.save({"state_dict": sae.state_dict(), "d_in": sae.d_in, "n_latents": sae.n_latents,
                "k": sae.k, "info": info}, path)


def load_sae(path: str) -> TopKSAE:
    """Load a frozen autoencoder in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(ckpt["d_in"], ckpt["n_latents"], ckpt["k"])
    sae.load_state_dict(ckpt["state_dict"])
    sae.requires_grad_(False)
    return sae.eval()


@torch.inference_mode()
def encode_np(sae: TopKSAE, h: np.ndarray, device: torch.device, batch: int = 16384) -> np.ndarray:
    """Encode activations [..., d] to latents [..., m] as float32."""
    flat = torch.from_numpy(h.reshape(-1, h.shape[-1])).float()
    sae = sae.to(device)
    out = [sae.encode(flat[s:s + batch].to(device)).cpu() for s in range(0, flat.shape[0], batch)]
    return torch.cat(out).numpy().reshape(*h.shape[:-1], sae.n_latents)


@torch.inference_mode()
def reconstruct_np(sae: TopKSAE, h: np.ndarray, device: torch.device, batch: int = 16384) -> np.ndarray:
    """Reconstruct activations [..., d] through the autoencoder."""
    flat = torch.from_numpy(h.reshape(-1, h.shape[-1])).float()
    sae = sae.to(device)
    out = [sae(flat[s:s + batch].to(device))[0].cpu() for s in range(0, flat.shape[0], batch)]
    return torch.cat(out).numpy().reshape(h.shape)


def latent_stats(z: np.ndarray) -> dict[str, Any]:
    """Sparsity statistics for latents of shape [..., m].

    Returns:
        Mean L0 per token, the dead-feature ratio on this split, and the
        per-feature activation frequency.
    """
    flat = z.reshape(-1, z.shape[-1])
    active = flat > 0
    freq = active.mean(axis=0)
    return {"mean_l0": float(active.sum(axis=1).mean()), "dead_ratio": float((freq == 0).mean()),
            "frequency": freq}
