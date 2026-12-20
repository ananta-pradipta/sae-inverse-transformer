"""Extract frozen internal activations at named sites."""

from __future__ import annotations

import numpy as np
import torch

from src.data import Prepared
from src.models.itransformer import _Forecaster


@torch.inference_mode()
def extract(model: _Forecaster, prep: Prepared, idx: np.ndarray, sites: list[str],
            device: torch.device, batch: int = 1024) -> dict[str, np.ndarray]:
    """Capture activations for every origin at the requested sites.

    Args:
        model: A frozen forecaster.
        prep: The prepared dataset.
        idx: Forecast-origin row indices (order is preserved).
        sites: Site names to capture.
        device: Torch device.
        batch: Number of windows per chunk.

    Returns:
        Mapping from site name to a float32 array of shape [len(idx), N, d].
    """
    unknown = [s for s in sites if s not in model.sites]
    if unknown:
        raise ValueError(f"Sites not exposed by the model: {unknown}")
    model.eval()
    x_all = prep.windows(idx)
    captured: dict[str, list[torch.Tensor]] = {s: [] for s in sites}

    def capture(name: str, h: torch.Tensor) -> torch.Tensor:
        if name in captured:
            captured[name].append(h.detach().float().cpu())
        return h

    for start in range(0, len(idx), batch):
        model(x_all[start:start + batch].to(device), capture)
    return {s: torch.cat(v).numpy() for s, v in captured.items()}
