"""Residual-preserving activation interventions on the frozen forecaster.

For a source token i at a named site the intervention is

    h_prime[t, i] = h[t, i] + alpha * coef[t, i] * direction

with every other token unchanged. The original activation is the base, so the
autoencoder reconstruction error is preserved. The modified activation is never
re-encoded and the full reconstruction is never inserted during steering.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.models.itransformer import _Forecaster


def add_at_token(site: str, src: torch.Tensor, delta: torch.Tensor):
    """Build a site callback that adds ``delta[b]`` to token ``src[b]`` at ``site``."""
    rows = torch.arange(src.shape[0], device=src.device)

    def fn(name: str, h: torch.Tensor) -> torch.Tensor:
        if name != site:
            return h
        out = h.clone()
        out[rows, src] = out[rows, src] + delta
        return out

    return fn


def replace_site(site: str, replacement):
    """Build a site callback that replaces the whole tensor at ``site``."""
    def fn(name: str, h: torch.Tensor) -> torch.Tensor:
        return replacement(h) if name == site else h
    return fn


def sample_examples(z_j: np.ndarray, eligible: np.ndarray, cap: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Choose active source token-window examples by a fixed rule.

    Examples are tokens with positive activation among eligible rows. If more
    than ``cap`` exist, a uniform sample without replacement is drawn with the
    fixed seed. Selection never looks at forecasts or effects.

    Args:
        z_j: Activations of the selected feature, shape [T, N].
        eligible: Boolean mask [T, N] of rows where the concept is defined.
        cap: Maximum number of examples.
        seed: Sampling seed.

    Returns:
        A tuple of (row positions within the split, source industry indices),
        sorted by row then industry.
    """
    rows, src = np.nonzero((z_j > 0) & eligible & np.isfinite(z_j))
    if rows.size > cap:
        keep = np.sort(np.random.default_rng(seed).choice(rows.size, size=cap, replace=False))
        rows, src = rows[keep], src[keep]
    return rows, src


@torch.inference_mode()
def intervention_deltas(model: _Forecaster, x: torch.Tensor, src: np.ndarray, coef: np.ndarray,
                        directions: np.ndarray, alphas: list[float], site: str, scale: float,
                        device: torch.device, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Forecast changes for single-token interventions.

    Args:
        model: Frozen forecaster in eval mode.
        x: Scaled input windows for the examples, shape [E, L, N].
        src: Source industry index per example, shape [E].
        coef: Scalar coefficient per example (the feature activation), shape [E].
        directions: Unit directions in activation space, shape [D, d].
        alphas: Intervention strengths.
        site: Intervention site name.
        scale: Target scale used in training (100 = percentage points).
        device: Torch device.
        batch: Forward passes per chunk.

    Returns:
        A tuple of (clean forecasts [E, N], deltas [E, D, A, N]) in decimal
        volatility units, where delta = modified forecast minus clean forecast.
    """
    model.eval()
    n_ex, n_dir, n_alpha = len(src), directions.shape[0], len(alphas)
    x_dev = x.to(device)
    clean = torch.cat([model(x_dev[s:s + batch]) for s in range(0, n_ex, batch)]) / scale
    src_t = torch.as_tensor(src, device=device)
    coef_t = torch.as_tensor(coef, dtype=torch.float32, device=device)
    dirs = torch.as_tensor(directions, dtype=torch.float32, device=device)
    alpha_t = torch.as_tensor(alphas, dtype=torch.float32, device=device)
    e_idx, d_idx, a_idx = torch.meshgrid(
        torch.arange(n_ex, device=device), torch.arange(n_dir, device=device),
        torch.arange(n_alpha, device=device), indexing="ij")
    e_idx, d_idx, a_idx = e_idx.reshape(-1), d_idx.reshape(-1), a_idx.reshape(-1)
    out = torch.empty(e_idx.shape[0], clean.shape[1], dtype=torch.float32)
    for start in range(0, e_idx.shape[0], batch):
        e, d, a = (v[start:start + batch] for v in (e_idx, d_idx, a_idx))
        delta = (alpha_t[a] * coef_t[e])[:, None] * dirs[d]
        pred = model(x_dev[e], add_at_token(site, src_t[e], delta)) / scale
        out[start:start + batch] = (pred - clean[e]).cpu()
    return clean.cpu().numpy(), out.reshape(n_ex, n_dir, n_alpha, -1).numpy()


def effect_measures(deltas: np.ndarray, src: np.ndarray) -> dict[str, np.ndarray]:
    """Self, other, and all-target absolute effects plus the signed self effect.

    Args:
        deltas: Forecast changes, shape [E, ..., N].
        src: Source industry per example, shape [E].

    Returns:
        Arrays of shape [E, ...]: ``self_abs``, ``other_abs`` (mean over
        targets other than the source), ``all_abs`` (mean over all targets),
        and ``self_signed``.
    """
    n = deltas.shape[-1]
    index = src.reshape((-1,) + (1,) * (deltas.ndim - 1))
    self_signed = np.take_along_axis(deltas, np.broadcast_to(index, deltas.shape[:-1] + (1,)), axis=-1)[..., 0]
    abs_sum = np.abs(deltas).sum(axis=-1)
    return {"self_abs": np.abs(self_signed), "other_abs": (abs_sum - np.abs(self_signed)) / (n - 1),
            "all_abs": abs_sum / n, "self_signed": self_signed}


def max_offdiagonal(deltas: np.ndarray, src: np.ndarray) -> float:
    """Largest absolute forecast change on any token other than the source."""
    masked = np.abs(deltas).copy()
    index = src.reshape((-1,) + (1,) * (deltas.ndim - 1))
    np.put_along_axis(masked, np.broadcast_to(index, deltas.shape[:-1] + (1,)), 0.0, axis=-1)
    return float(masked.max()) if masked.size else 0.0


def source_target_matrix(deltas: np.ndarray, src: np.ndarray, n: int) -> dict[str, Any]:
    """Source-by-target mean signed and absolute effects with counts.

    Args:
        deltas: Forecast changes for one intervention setting, shape [E, N].
        src: Source industry per example, shape [E].
        n: Number of industries.

    Returns:
        ``signed`` and ``abs`` matrices [N, N] (NaN for sources with no
        examples, never zero-filled) and ``count`` [N].
    """
    signed = np.full((n, n), np.nan)
    absolute = np.full((n, n), np.nan)
    count = np.bincount(src, minlength=n)
    for i in np.flatnonzero(count):
        rows = deltas[src == i]
        signed[i], absolute[i] = rows.mean(axis=0), np.abs(rows).mean(axis=0)
    return {"signed": signed, "abs": absolute, "count": count}


def group_localization(deltas: np.ndarray, src: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Same-group minus outside-group mean absolute effect per example.

    Args:
        deltas: Forecast changes, shape [E, ..., N].
        src: Source industry per example (must be group members), shape [E].
        group_ids: Group id per industry, -1 for ungrouped.

    Returns:
        Contrast of shape [E, ...]; NaN where the source has no group.
    """
    n = deltas.shape[-1]
    out = np.full(deltas.shape[:-1], np.nan)
    absolute = np.abs(deltas)
    for i in np.unique(src):
        if group_ids[i] < 0:
            continue
        same = (group_ids == group_ids[i]) & (np.arange(n) != i)
        outside = group_ids != group_ids[i]
        rows = src == i
        out[rows] = absolute[rows][..., same].mean(axis=-1) - absolute[rows][..., outside].mean(axis=-1)
    return out
