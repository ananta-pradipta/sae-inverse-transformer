"""Local attention contrast of a frozen forecaster block (Study 3 pilot).

For one block and its actual input ``h`` (the tensor entering the attention
branch; blocks are post-norm, so no normalisation precedes it), this module
computes, with the same weights and the same input:

    a_full  = projected attention output with all tokens visible
    a_self  = projected attention output under the diagonal-only mask
    delta   = a_full - a_self
    peer    = projected sum over j != i of p_ij v_j (the peer message)

The identity ``delta = peer - P[(1 - p_ii) v_i]`` holds per head before the
output projection ``P`` (the output bias cancels in ``delta``; ``peer`` carries
no bias).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.models.itransformer import _Forecaster


@dataclass
class Branches:
    """Attention-branch tensors of one block.

    Attributes:
        h: Block input, shape [B, N, d].
        a_full: Full attention output before residual and norm, shape [B, N, d].
        a_self: Self-only attention output, shape [B, N, d].
        delta: ``a_full - a_self``, shape [B, N, d].
        peer: Peer message without output bias, shape [B, N, d].
        self_term: Projected ``(1 - p_ii) v_i`` without bias, shape [B, N, d].
        own: Projected ``p_ii v_i`` without bias (the direct self contribution), shape [B, N, d].
        uniform: Projected ``(1 - p_ii) mean_{j != i} v_j`` without bias: the peer
            message under uniform peer weights with the self mass preserved.
        p_self: Self-attention weight per head, shape [B, heads, N].
        entropy: Attention entropy per head and token, shape [B, heads, N].
    """

    h: torch.Tensor
    a_full: torch.Tensor
    a_self: torch.Tensor
    delta: torch.Tensor
    peer: torch.Tensor
    self_term: torch.Tensor
    own: torch.Tensor
    uniform: torch.Tensor
    p_self: torch.Tensor
    entropy: torch.Tensor


@torch.no_grad()
def branches(attention: nn.MultiheadAttention, h: torch.Tensor) -> Branches:
    """Compute the full, self-only, and peer attention branches for input ``h``.

    Args:
        attention: The block's attention module, in eval mode.
        h: Block input of shape [B, N, d].

    Returns:
        The branch tensors; see :class:`Branches`.
    """
    if attention.training:
        raise RuntimeError("The attention module must be in eval mode.")
    b, n, d = h.shape
    heads = attention.num_heads
    a_full, p = attention(h, h, h, need_weights=True, average_attn_weights=False)
    mask = ~torch.eye(n, dtype=torch.bool, device=h.device)
    a_self, _ = attention(h, h, h, need_weights=False, attn_mask=mask)
    w_v, b_v = attention.in_proj_weight[2 * d:], attention.in_proj_bias[2 * d:]
    v = (h @ w_v.T + b_v).view(b, n, heads, d // heads)            # [B, N, heads, dh]
    p_self = torch.diagonal(p, dim1=-2, dim2=-1)                    # [B, heads, N]
    w_o = attention.out_proj.weight
    scaled = (1.0 - p_self).permute(0, 2, 1).unsqueeze(-1) * v      # (1 - p_ii) v_i per head
    self_term = scaled.reshape(b, n, d) @ w_o.T
    own = (p_self.permute(0, 2, 1).unsqueeze(-1) * v).reshape(b, n, d) @ w_o.T
    peer = a_full - attention.out_proj.bias - own
    peer_mean = (v.sum(1, keepdim=True) - v) / max(n - 1, 1)        # mean over j != i of v_j
    uniform = ((1.0 - p_self).permute(0, 2, 1).unsqueeze(-1) * peer_mean).reshape(b, n, d) @ w_o.T
    entropy = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    return Branches(h, a_full, a_self, a_full - a_self, peer, self_term, own, uniform, p_self, entropy)


@torch.no_grad()
def block_inputs(model: _Forecaster, x: torch.Tensor) -> list[torch.Tensor]:
    """Return the input of every block's attention branch on a clean forward pass.

    Args:
        model: A frozen full forecaster in eval mode.
        x: Scaled input windows of shape [B, L, N].

    Returns:
        One tensor of shape [B, N, d] per block, in forward order.
    """
    captured: list[torch.Tensor] = []

    def capture(name: str, h: torch.Tensor) -> torch.Tensor:
        if name == "embedding" or (name.endswith(".output") and len(captured) < len(model.blocks)):
            captured.append(h)
        return h

    model(x, capture)
    return captured[: len(model.blocks)]
