"""Forecasting backbones with named intervention sites.

``ITransformer`` is a minimal variate-token encoder after Liu et al. (2024),
adapted to nonnegative scalar volatility regression. ``ChannelMLP`` is the
attention-free control with the same width and head. Neither is a
reproduction of published benchmark scores.

Divergences from the reference iTransformer: scalar softplus head instead of a
horizon projection; no instance normalisation or de-normalisation; no calendar
covariate tokens; ``torch.nn.MultiheadAttention`` in place of the reference
attention module; linear layers instead of 1x1 convolutions in the
feed-forward network.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn
import torch.nn.functional as F

SiteFn = Callable[[str, torch.Tensor], torch.Tensor]

ITRANSFORMER_SITES: list[str] = [
    "embedding",
    "block1.post_attention", "block1.output",
    "block2.post_attention", "block2.output",
    "block3.post_attention", "block3.output",
    "pre_head",
]


def _identity(_: str, h: torch.Tensor) -> torch.Tensor:
    return h


class _Block(nn.Module):
    """Post-norm encoder block; attention is omitted when ``n_heads`` is 0."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attention = (
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            if n_heads > 0 else None
        )
        self.norm1 = nn.LayerNorm(d_model) if n_heads > 0 else None
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)


class _Forecaster(nn.Module):
    """Shared implementation of the variate-token forecaster.

    Args:
        lookback: Input window length L.
        d_model: Hidden size.
        n_blocks: Number of encoder blocks.
        n_heads: Attention heads; 0 builds the attention-free control.
        d_ff: Feed-forward hidden size.
        dropout: Dropout probability (inactive in eval mode).
        head: "softplus" (positive output, pilot study) or "linear" (real-valued
            output, relative-volatility study).
        self_only: If True, every token attends only to itself (the twin
            control). The mask is applied in training and inference; setting
            the attribute on a trained full model masks at inference only.
    """

    def __init__(self, lookback: int, d_model: int, n_blocks: int, n_heads: int,
                 d_ff: int, dropout: float, head: str = "softplus",
                 self_only: bool = False) -> None:
        super().__init__()
        if head not in ("softplus", "linear"):
            raise ValueError(f"Unknown head: {head}")
        self.head_kind = head
        self.self_only = self_only
        self.embedding = nn.Linear(lookback, d_model)
        self.blocks = nn.ModuleList(
            [_Block(d_model, n_heads, d_ff, dropout) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.has_attention = n_heads > 0
        # Study 3: when True, the raw attention branch and its peer message are
        # exposed as sites. The default path (False) is unchanged.
        self.branch_sites = False

    @property
    def sites(self) -> list[str]:
        """Names of the sites exposed by this model, in forward order."""
        names = ["embedding"]
        for l in range(1, len(self.blocks) + 1):
            if self.has_attention:
                if self.branch_sites:
                    names += [f"block{l}.peer", f"block{l}.attention"]
                names.append(f"block{l}.post_attention")
            names.append(f"block{l}.output")
        return names + ["pre_head"]

    def forward(self, x: torch.Tensor, site_fn: Optional[SiteFn] = None) -> torch.Tensor:
        """Forecast volatility in percentage points.

        Args:
            x: Scaled returns of shape [B, L, N].
            site_fn: Optional callback ``(site_name, tensor) -> tensor``. The
                returned tensor replaces the activation in the downstream path.

        Returns:
            Positive forecasts of shape [B, N] (percentage-point units).
        """
        site = site_fn or _identity
        h = self.embedding(x.transpose(1, 2))  # [B, N, d]
        h = site("embedding", h)
        for l, block in enumerate(self.blocks, start=1):
            if block.attention is not None:
                mask = None
                if self.self_only:
                    mask = ~torch.eye(h.shape[1], dtype=torch.bool, device=h.device)
                a, _ = block.attention(h, h, h, need_weights=False, attn_mask=mask)
                if self.branch_sites:
                    a = self._branch_sites(l, block.attention, h, a, site)
                h = block.norm1(h + block.dropout(a))
                h = site(f"block{l}.post_attention", h)
            h = block.norm2(h + block.dropout(block.ffn(h)))
            h = site(f"block{l}.output", h)
        h = self.final_norm(h)
        h = site("pre_head", h)
        if self.head_kind == "linear":
            return self.head(h).squeeze(-1)
        return F.softplus(self.head(h)).squeeze(-1) + 1e-6


    def _branch_sites(self, l: int, attention: nn.MultiheadAttention, h: torch.Tensor,
                      a: torch.Tensor, site: SiteFn) -> torch.Tensor:
        """Expose the peer message and the raw attention output of block ``l``.

        ``block{l}.peer`` is the projected sum over other tokens of
        ``p_ij v_j`` (no output bias); a replacement ``m_new`` changes the
        branch output to ``a - m + m_new``. ``block{l}.attention`` is the
        branch output before the residual connection and normalisation. If the
        callback returns its input, ``a`` is passed through untouched.
        """
        if self.self_only or self.training:
            raise RuntimeError("Branch sites require the full model in eval mode.")
        from src.study3.attention_contrast import branches  # local import: avoids a cycle
        peer = branches(attention, h).peer
        new_peer = site(f"block{l}.peer", peer)
        if new_peer is not peer:
            a = a + (new_peer - peer)
        return site(f"block{l}.attention", a)


class ITransformer(_Forecaster):
    """Inverted Transformer: one token per variate, attention across variates."""

    def __init__(self, lookback: int = 60, d_model: int = 128, n_blocks: int = 3,
                 n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1,
                 head: str = "softplus", self_only: bool = False) -> None:
        super().__init__(lookback, d_model, n_blocks, n_heads, d_ff, dropout, head, self_only)


class ChannelMLP(_Forecaster):
    """Channel-independent control: the same encoder without cross-token attention."""

    def __init__(self, lookback: int = 60, d_model: int = 128, n_blocks: int = 3,
                 d_ff: int = 256, dropout: float = 0.1, **_: object) -> None:
        super().__init__(lookback, d_model, n_blocks, 0, d_ff, dropout)


def build_forecaster(kind: str, lookback: int, cfg: dict) -> _Forecaster:
    """Build a forecaster by name ("itransformer", "twin", or "mlp").

    "twin" is the iTransformer with self-only attention. The optional
    configuration key ``head`` selects the output head (default "softplus").
    """
    kwargs = dict(lookback=lookback, d_model=cfg["d_model"], n_blocks=cfg["n_blocks"],
                  d_ff=cfg["d_ff"], dropout=cfg["dropout"])
    head = cfg.get("head", "softplus")
    if kind == "itransformer":
        return ITransformer(n_heads=cfg["n_heads"], head=head, **kwargs)
    if kind == "twin":
        return ITransformer(n_heads=cfg["n_heads"], head=head, self_only=True, **kwargs)
    if kind == "mlp":
        return ChannelMLP(**kwargs)
    raise ValueError(f"Unknown forecaster kind: {kind}")
