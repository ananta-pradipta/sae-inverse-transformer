"""Concept proxies of the redesigned study (protocol_v2, Section 6.1).

All proxies use raw decimal returns through the forecast origin t and never
look ahead. T1 to T3 depend on an industry's own history; C1 and C2 depend on
the other industries.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CONCEPTS: list[str] = ["T1", "T2", "T3", "C1", "C2"]
OWN_HISTORY: list[str] = ["T1", "T2", "T3"]
CROSS_VARIABLE: list[str] = ["C1", "C2"]
EXPLORATORY: list[str] = ["E_REL_VOL", "E_MKT_CORR"]


def _trailing_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing sum over ``window`` rows ending at each row; NaN where incomplete."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    csum = np.cumsum(np.where(np.isnan(x), 0.0, x), axis=0)
    nan_count = np.cumsum(np.isnan(x), axis=0)
    out[window - 1:] = csum[window - 1:] - np.concatenate([np.zeros((1,) + x.shape[1:]), csum[:-window]])
    bad = nan_count[window - 1:] - np.concatenate([np.zeros((1,) + x.shape[1:]), nan_count[:-window]])
    out[window - 1:][bad > 0] = np.nan
    return out


def _trailing_max(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing maximum over ``window`` rows ending at each row; NaN where incomplete."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    view = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)  # [T-w+1, N, w]
    out[window - 1:] = view.max(axis=-1)  # NaN propagates
    return out


def own_log_vol(returns: np.ndarray, window: int, eps: float) -> np.ndarray:
    """L[t, i] = log(sqrt(mean of the trailing ``window`` squared returns) + eps)."""
    return np.log(np.sqrt(_trailing_sum(returns ** 2, window) / window) + eps)


def group_index(industries: list[str], groups: dict[str, list[str]]) -> np.ndarray:
    """Group id per industry, -1 for industries outside every group."""
    gid = -np.ones(len(industries), dtype=np.int64)
    for g, members in enumerate(groups.values()):
        for name in members:
            gid[industries.index(name)] = g
    return gid


def compute_proxies(returns: np.ndarray, industries: list[str], groups: dict[str, list[str]],
                    cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute the five primary proxies and the exploratory ones.

    Args:
        returns: Raw decimal returns, shape [T, N]; NaN for missing.
        industries: Ordered industry labels.
        groups: Fixed industry grouping for C2.
        cfg: The ``concepts`` configuration block (``window``, ``corr_window``,
            ``log_eps``, ``ratio_eps``).

    Returns:
        Proxy name to array [T, N]. C2 is NaN for industries outside every
        group. A proxy is NaN wherever an ingredient is missing.
    """
    w, n = cfg["window"], returns.shape[1]
    sq = returns ** 2
    total = _trailing_sum(sq, w)
    log_vol = np.log(np.sqrt(total / w) + cfg["log_eps"])
    downside = _trailing_sum(sq * (returns < 0), w) / (total + cfg["ratio_eps"])
    concentration = _trailing_max(sq, w) / (total + cfg["ratio_eps"])
    row_sum = log_vol.sum(axis=1, keepdims=True)  # NaN if any industry is missing
    c1 = (row_sum - log_vol) / (n - 1)
    gid = group_index(industries, groups)
    c2 = np.full_like(log_vol, np.nan)
    for i in range(n):
        if gid[i] < 0:
            continue
        same = gid == gid[i]
        same[i] = False
        outside = gid != gid[i]
        c2[:, i] = log_vol[:, same].mean(axis=1) - log_vol[:, outside].mean(axis=1)
    out = {"T1": log_vol, "T2": downside, "T3": concentration, "C1": c1, "C2": c2,
           "E_REL_VOL": log_vol - row_sum / n}
    # Exploratory: trailing correlation of each industry with the leave-one-out market return.
    cw = cfg["corr_window"]
    market = (np.nansum(returns, axis=1, keepdims=True) - returns) / (n - 1)
    market[np.isnan(returns).any(axis=1)] = np.nan
    mean_r, mean_m = _trailing_sum(returns, cw) / cw, _trailing_sum(market, cw) / cw
    cov = _trailing_sum(returns * market, cw) / cw - mean_r * mean_m
    var_r = _trailing_sum(sq, cw) / cw - mean_r ** 2
    var_m = _trailing_sum(market ** 2, cw) / cw - mean_m ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.sqrt(var_r * var_m)
    out["E_MKT_CORR"] = np.where((var_r > 0) & (var_m > 0), corr, np.nan)
    return out


def eligible_mask(concept: str, group_ids: np.ndarray) -> np.ndarray:
    """Industries for which a concept is defined (C2: group members only)."""
    return group_ids >= 0 if concept == "C2" else np.ones(group_ids.shape[0], dtype=bool)
