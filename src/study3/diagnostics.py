"""Source diagnostics for the attention branch (Study 3).

``Moments`` accumulates, for a set of branch tensors, the split of variance
into a date-common part (shared by all industries on a date) and a within-date
part, and regressions of selected tensors on the token's own block input.
``forward_peer_mode`` reruns the frozen forecaster with the peer message of
chosen blocks removed or replaced by its uniform-weight counterpart.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from src.models.itransformer import _Forecaster
from src.study3.attention_contrast import Branches, branches

QUANTITIES = ["h", "a_full", "own", "peer", "uniform", "routing", "delta"]
REGRESSED = ["a_full", "peer", "routing", "delta"]
RIDGE = 1e-8


def tensors(br: Branches) -> dict[str, torch.Tensor]:
    """Named branch tensors, including the routing part ``peer - uniform``."""
    return {"h": br.h, "a_full": br.a_full, "own": br.own, "peer": br.peer, "uniform": br.uniform,
            "routing": br.peer - br.uniform, "delta": br.delta}


class Moments:
    """Streaming sums for the variance split and the regressions on ``h``."""

    def __init__(self, d: int) -> None:
        self.dates = 0
        self.tokens = 0
        self.sum_mean = {q: np.zeros(d) for q in QUANTITIES}
        self.sum_mean_sq = {q: 0.0 for q in QUANTITIES}
        self.within = {q: 0.0 for q in QUANTITIES}
        self.gram = np.zeros((d + 1, d + 1))
        self.gram_w = np.zeros((d, d))
        self.cross = {q: np.zeros((d + 1, d)) for q in REGRESSED}
        self.cross_w = {q: np.zeros((d, d)) for q in REGRESSED}
        self.p_self: list[np.ndarray] = []
        self.p_self_head: Optional[np.ndarray] = None
        self.a_minus_peer_sq = 0.0
        self.a_sq = 0.0
        self.entropy_sum = 0.0
        self.entropy_n = 0

    def update(self, br: Branches) -> None:
        """Add one batch of branch tensors (shape [B, N, d])."""
        t = {q: x.double() for q, x in tensors(br).items()}
        b, n, d = t["h"].shape
        self.dates += b
        self.tokens += b * n
        centred = {}
        for q, x in t.items():
            m = x.mean(1, keepdim=True)
            centred[q] = x - m
            self.sum_mean[q] += m.sum((0, 1)).cpu().numpy()
            self.sum_mean_sq[q] += float((m ** 2).sum())
            self.within[q] += float((centred[q] ** 2).sum())
        x = torch.cat([torch.ones(b, n, 1, dtype=torch.float64, device=t["h"].device), t["h"]], -1)
        x = x.reshape(-1, d + 1)
        xw = centred["h"].reshape(-1, d)
        self.gram += (x.T @ x).cpu().numpy()
        self.gram_w += (xw.T @ xw).cpu().numpy()
        for q in REGRESSED:
            self.cross[q] += (x.T @ t[q].reshape(-1, d)).cpu().numpy()
            self.cross_w[q] += (xw.T @ centred[q].reshape(-1, d)).cpu().numpy()
        self.p_self.append(br.p_self.mean(1).flatten().cpu().numpy())
        head = br.p_self.double().sum((0, 2)).cpu().numpy()
        self.p_self_head = head if self.p_self_head is None else self.p_self_head + head
        self.a_minus_peer_sq += float(((t["a_full"] - t["peer"]) ** 2).sum())
        self.a_sq += float((t["a_full"] ** 2).sum())
        self.entropy_sum += float(br.entropy.sum())
        self.entropy_n += br.entropy.numel()

    def variance(self, q: str) -> tuple[float, float, float]:
        """Return (total sum of squares, between-date part, within-date part)."""
        n = self.tokens // self.dates
        mu = self.sum_mean[q] / self.dates
        between = n * (self.sum_mean_sq[q] - self.dates * float(mu @ mu))
        return between + self.within[q], between, self.within[q]

    def fit(self, q: str) -> tuple[np.ndarray, np.ndarray]:
        """Least-squares coefficients of ``q`` on ``[1, h]`` and on within-date ``h``."""
        eye, eye_w = np.eye(len(self.gram)), np.eye(len(self.gram_w))
        beta = np.linalg.solve(self.gram + RIDGE * np.trace(self.gram) / len(eye) * eye, self.cross[q])
        beta_w = np.linalg.solve(self.gram_w + RIDGE * np.trace(self.gram_w) / len(eye_w) * eye_w,
                                 self.cross_w[q])
        return beta, beta_w

    def r2(self, q: str, beta: np.ndarray, beta_w: np.ndarray) -> tuple[float, float]:
        """R-squared of fixed coefficients on these rows, pooled and within date."""
        total, _, within = self.variance(q)
        mu = self.sum_mean[q] / self.dates
        yy = total + self.tokens * float(mu @ mu)
        rss = yy - 2 * float((beta * self.cross[q]).sum()) + float((beta * (self.gram @ beta)).sum())
        rss_w = within - 2 * float((beta_w * self.cross_w[q]).sum()) \
            + float((beta_w * (self.gram_w @ beta_w)).sum())
        return (1 - rss / total if total > 0 else np.nan, 1 - rss_w / within if within > 0 else np.nan)


@torch.no_grad()
def collect(model: _Forecaster, windows: torch.Tensor, device: torch.device, batch: int = 256) -> list[Moments]:
    """Accumulate moments for every block over the given input windows."""
    from src.study3.attention_contrast import block_inputs
    out = [Moments(model.embedding.out_features) for _ in model.blocks]
    for start in range(0, len(windows), batch):
        x = windows[start:start + batch].to(device)
        for l, h in enumerate(block_inputs(model, x)):
            out[l].update(branches(model.blocks[l].attention, h))
    return out


def moment_rows(stats: dict[str, list[Moments]], base: dict[str, Any]) -> list[dict[str, Any]]:
    """Table rows for the variance split; regressions are fitted on ``stats['train']``."""
    rows = []
    for l in range(len(stats["train"])):
        fits = {q: stats["train"][l].fit(q) for q in REGRESSED}
        for split, blocks in stats.items():
            m = blocks[l]
            p = np.concatenate(m.p_self)
            n = m.tokens // m.dates
            for q in QUANTITIES:
                total, between, _ = m.variance(q)
                r2, r2_w = m.r2(q, *fits[q]) if q in REGRESSED else (np.nan, np.nan)
                rows.append({**base, "block": l + 1, "split": split, "quantity": q, "n_dates": m.dates,
                             "variance_per_token": total / m.tokens,
                             "date_common_share": between / total if total > 0 else np.nan,
                             "r2_from_own_h_pooled": r2, "r2_from_own_h_within_date": r2_w,
                             "self_weight_mean": float(p.mean()), "uniform_weight": 1.0 / n,
                             "self_weight_by_head": " ".join(f"{v:.4f}" for v in m.p_self_head / m.tokens),
                             "a_minus_peer_norm_sq_over_a_norm_sq": m.a_minus_peer_sq / m.a_sq,
                             "entropy_over_log_n": m.entropy_sum / m.entropy_n / float(np.log(n))})
    return rows


@torch.no_grad()
def forward_peer_mode(model: _Forecaster, x: torch.Tensor, modes: dict[int, str]) -> torch.Tensor:
    """Forecast with the peer message of some blocks altered.

    Args:
        model: Frozen full forecaster in eval mode.
        x: Scaled input windows [B, L, N].
        modes: One-based block index to "zero" (peer message removed) or
            "uniform" (peer message replaced by its uniform-weight counterpart).
            Blocks not listed run unchanged; an empty mapping reproduces the
            clean forecast.

    Returns:
        Forecasts [B, N].
    """
    if model.self_only or model.training or model.head_kind != "linear":
        raise RuntimeError("Expected the full linear-head model in eval mode.")
    h = model.embedding(x.transpose(1, 2))
    for l, block in enumerate(model.blocks, start=1):
        a, _ = block.attention(h, h, h, need_weights=False)
        mode = modes.get(l)
        if mode is not None:
            br = branches(block.attention, h)
            if mode == "zero":
                a = a - br.peer
            elif mode == "uniform":
                a = a - br.peer + br.uniform
            else:
                raise ValueError(f"Unknown peer mode: {mode}")
        h = block.norm1(h + a)
        h = block.norm2(h + block.ffn(h))
    return model.head(model.final_norm(h)).squeeze(-1)
