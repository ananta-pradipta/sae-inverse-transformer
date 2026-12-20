"""Top-K sparse autoencoder (simplified after Gao et al., 2025) and dense control.

    z     = TopK_k(ReLU(W_e (h - b_d) + b_e))
    h_hat = W_d z + b_d

Decoder columns are kept at unit L2 norm. With ``k=None`` the Top-K step is
skipped, which gives the dense overcomplete autoencoder control. This is not
an exact replication of the large-scale recipe (no auxiliary loss).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class TopKSAE(nn.Module):
    """Sparse autoencoder with a hard Top-K activation.

    Args:
        d_in: Activation dimension.
        n_latents: Dictionary size.
        k: Maximum number of active latents per token; None disables Top-K.
        init_mean: Optional training activation mean used to set the decoder bias.
    """

    def __init__(self, d_in: int, n_latents: int, k: Optional[int],
                 init_mean: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.d_in, self.n_latents, self.k = d_in, n_latents, k
        decoder = F.normalize(torch.randn(d_in, n_latents), dim=0)
        self.W_d = nn.Parameter(decoder)                      # columns are directions d_j
        self.W_e = nn.Parameter(decoder.t().clone())          # rows are encoder vectors
        self.b_e = nn.Parameter(torch.zeros(n_latents))
        self.b_d = nn.Parameter(torch.zeros(d_in) if init_mean is None else init_mean.clone())

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        """Return nonnegative latents with at most ``k`` nonzeros per token."""
        pre = F.relu(F.linear(h - self.b_d, self.W_e, self.b_e))
        if self.k is None or self.k >= self.n_latents:
            return pre
        values, indices = torch.topk(pre, self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, indices, values)

    def pre_activation(self, h: torch.Tensor) -> torch.Tensor:
        """Return the nonnegative encoder output before the Top-K step."""
        return F.relu(F.linear(h - self.b_d, self.W_e, self.b_e))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Map latents back to activation space."""
        return F.linear(z, self.W_d, self.b_d)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (reconstruction, latents)."""
        z = self.encode(h)
        return self.decode(z), z

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Project decoder columns back to unit L2 norm."""
        self.W_d.copy_(F.normalize(self.W_d, dim=0))

    def direction(self, j: int) -> torch.Tensor:
        """Return decoder direction d_j (a column of W_d), shape [d_in]."""
        return self.W_d[:, j]
