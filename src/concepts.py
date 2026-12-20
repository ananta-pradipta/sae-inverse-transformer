"""Pre-registered concept proxies, computed from raw decimal returns through t.

Every proxy at origin t uses only returns dated t or earlier. Proxies are used
to analyse frozen representations and never to train a model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

CONCEPTS: list[str] = ["T1", "T2", "T3", "C1", "C2"]
TEMPORAL: list[str] = ["T1", "T2", "T3"]
CROSS: list[str] = ["C1", "C2"]
CONCEPT_LABELS: dict[str, str] = {
    "T1": "Elevated historical volatility",
    "T2": "Directional momentum",
    "T3": "Recent extreme shocks",
    "C1": "Market-wide co-movement",
    "C2": "Industry-group co-movement",
}
# Exploratory proxies never enter the primary registry, candidate selection,
# the confirmatory family, or the H3a aggregate.
EXPLORATORY: list[str] = ["E_VOL_ACCEL"]


def trailing_rms(returns: np.ndarray, window: int) -> np.ndarray:
    """R_w(t, i) = sqrt(mean(r[t-w+1:t+1, i] ** 2)); NaN if the window is incomplete."""
    out = np.full_like(returns, np.nan, dtype=np.float64)
    if returns.shape[0] >= window:
        view = sliding_window_view(returns, window, axis=0)  # [T-w+1, N, w]
        out[window - 1:] = np.sqrt(np.mean(view ** 2, axis=-1))
    return out


def trailing_max_abs(returns: np.ndarray, window: int) -> np.ndarray:
    """max(abs(r[t-w+1:t+1, i])); NaN if the window is incomplete or has a NaN."""
    out = np.full_like(returns, np.nan, dtype=np.float64)
    if returns.shape[0] >= window:
        view = sliding_window_view(np.abs(returns), window, axis=0)
        out[window - 1:] = np.max(view, axis=-1)  # np.max propagates NaN
    return out


def trailing_compound(returns: np.ndarray, window: int) -> np.ndarray:
    """Signed compounded return, prod(1 + r[t-w+1:t+1, i]) - 1.

    Uses raw decimal simple returns through the origin. NaN if the window is
    incomplete or contains a missing return (missing returns are never filled).
    """
    out = np.full_like(returns, np.nan, dtype=np.float64)
    if returns.shape[0] >= window:
        view = sliding_window_view(returns, window, axis=0)
        out[window - 1:] = np.prod(1.0 + view, axis=-1) - 1.0  # np.prod propagates NaN
    return out


def vol_acceleration(returns: np.ndarray, short: int, long: int, eps: float) -> np.ndarray:
    """Exploratory proxy E_VOL_ACCEL = RMS_short / (RMS_long + eps).

    This was primary concept T2 in the first protocol draft. It is retained
    for exploratory use only.
    """
    return trailing_rms(returns, short) / (trailing_rms(returns, long) + eps)


def trailing_corr(returns: np.ndarray, window: int, chunk: int = 256) -> np.ndarray:
    """Trailing Pearson correlation matrices.

    Args:
        returns: Raw decimal returns, shape [T, N].
        window: Trailing window length in trading days.
        chunk: Number of origins processed per batch.

    Returns:
        Array [T, N, N] in float32. Entries are NaN where the window is
        incomplete, contains a missing return, or a series has zero variance.
    """
    t_len, n = returns.shape
    out = np.full((t_len, n, n), np.nan, dtype=np.float32)
    if t_len < window:
        return out
    view = sliding_window_view(returns, window, axis=0)  # [T-w+1, N, w]
    for start in range(0, view.shape[0], chunk):
        block = view[start:start + chunk]
        centred = block - block.mean(axis=-1, keepdims=True)
        norm = np.sqrt((centred ** 2).sum(axis=-1, keepdims=True))
        with np.errstate(divide="ignore", invalid="ignore"):
            unit = np.where(norm > 0, centred / norm, np.nan)
        rho = unit @ unit.transpose(0, 2, 1)
        out[window - 1 + start:window - 1 + start + block.shape[0]] = rho
    return out


def group_index(industries: list[str], groups: dict[str, list[str]]) -> np.ndarray:
    """Return a group id per industry (-1 for ungrouped industries)."""
    ids = np.full(len(industries), -1, dtype=np.int64)
    for g, members in enumerate(groups.values()):
        for name in members:
            if ids[industries.index(name)] != -1:
                raise ValueError(f"Industry {name} appears in more than one group.")
            ids[industries.index(name)] = g
    return ids


def cross_proxies(rho: np.ndarray, group_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute C1 and C2 from trailing correlation matrices.

    C1[t, i] is the mean signed correlation of industry i with the other N-1
    industries. C2[t, i] is the mean correlation with same-group peers minus
    the mean correlation with all industries outside the group; it is defined
    only for group members. Self-correlation is excluded. A proxy is NaN
    unless every correlation it depends on is finite.

    Args:
        rho: Trailing correlations, shape [T, N, N].
        group_ids: Group id per industry, -1 for ungrouped.

    Returns:
        A tuple (C1, C2), each of shape [T, N].
    """
    t_len, n, _ = rho.shape
    off = ~np.eye(n, dtype=bool)
    rho64 = rho.astype(np.float64)
    all_finite = np.isfinite(np.where(off[None], rho64, 0.0)).all(axis=-1)  # [T, N]
    c1 = np.where(off[None], rho64, 0.0).sum(axis=-1) / (n - 1)
    c1 = np.where(all_finite, c1, np.nan)
    c2 = np.full((t_len, n), np.nan, dtype=np.float64)
    for i in range(n):
        if group_ids[i] < 0:
            continue
        same = (group_ids == group_ids[i]) & (np.arange(n) != i)
        outside = group_ids != group_ids[i]
        value = rho64[:, i, same].mean(axis=-1) - rho64[:, i, outside].mean(axis=-1)
        c2[:, i] = np.where(all_finite[:, i], value, np.nan)
    return c1, c2


def compute_proxies(
    returns: np.ndarray, industries: list[str], groups: dict[str, list[str]],
    cfg: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute the five primary concept proxies.

    Args:
        returns: Raw decimal returns, shape [T, N].
        industries: Ordered industry labels.
        groups: Fixed industry grouping for C2.
        cfg: The ``concepts`` configuration block.

    Returns:
        A tuple of (proxy name to array [T, N], trailing correlations [T, N, N]).
    """
    r_long = trailing_rms(returns, cfg["long_window"])
    rho = trailing_corr(returns, cfg["corr_window"])
    c1, c2 = cross_proxies(rho, group_index(industries, groups))
    proxies = {
        "T1": r_long,
        "T2": trailing_compound(returns, cfg["momentum_window"]),
        "T3": trailing_max_abs(returns, cfg["short_window"]),
        "C1": c1,
        "C2": c2,
    }
    return proxies, rho


def persistence_diagnostic(returns: np.ndarray, lags: list[int]) -> dict[str, float]:
    """Mean across industries of the lagged autocorrelation of |r| and r^2.

    This diagnostic checks that the data exhibit volatility persistence; it is
    reported alongside T1 and is not itself a concept proxy.
    """
    out: dict[str, float] = {}
    for name, series in (("abs", np.abs(returns)), ("sq", returns ** 2)):
        for lag in lags:
            vals = []
            for i in range(series.shape[1]):
                a, b = series[lag:, i], series[:-lag, i]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0:
                    vals.append(np.corrcoef(a[ok], b[ok])[0, 1])
            out[f"acf_{name}_lag{lag}"] = float(np.mean(vals)) if vals else float("nan")
    return out
