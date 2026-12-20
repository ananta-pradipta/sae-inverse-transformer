"""Correlation targets and trailing correlation statistics (Study 3).

All functions take raw decimal returns of shape [T, N] and never look ahead
unless the name says "future". Pearson correlations use window-centred returns.
A window with a missing return or a constant series (centred sum of squares at
or below ``ZERO_SS``) is undefined: every output for that date is NaN, never
zero.
"""

from __future__ import annotations

import numpy as np

ZERO_SS = 1e-16  # centred sum of squares at or below this is treated as a constant series


def window_corr(window: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix of the columns of one window.

    Args:
        window: Returns of shape [W, N].

    Returns:
        Matrix [N, N] with unit diagonal, clipped to [-1, 1] for round-off; all
        NaN if any value is missing or any column is constant.
    """
    n = window.shape[1]
    if not np.isfinite(window).all():
        return np.full((n, n), np.nan)
    centred = window - window.mean(axis=0, keepdims=True)
    ss = (centred ** 2).sum(axis=0)
    if (ss <= ZERO_SS).any():
        return np.full((n, n), np.nan)
    q = centred / np.sqrt(ss)
    corr = np.clip(q.T @ q, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def row_stats(corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population standard deviation of the off-diagonal entries of each row."""
    n = corr.shape[0]
    off = corr[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    return off.mean(axis=1), off.std(axis=1)


def mean_future_corr(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Y[t, i] = mean over j != i of corr(r[t+1:t+horizon, i], r[t+1:t+horizon, j]).

    Args:
        returns: Raw decimal returns, shape [T, N].
        horizon: Number of future trading days.

    Returns:
        Targets [T, N] in correlation units; a whole row is NaN if the future
        window is incomplete, contains a missing return, or has a constant series.
    """
    t_len = returns.shape[0]
    out = np.full(returns.shape, np.nan, dtype=np.float64)
    for t in range(t_len - horizon):
        out[t] = row_stats(window_corr(returns[t + 1:t + 1 + horizon]))[0]
    return out


def trailing_corr_stats(returns: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population SD of each industry's trailing pairwise correlations.

    Args:
        returns: Raw decimal returns, shape [T, N].
        window: Trailing window length ending at the origin (inclusive).

    Returns:
        ``mean`` and ``sd`` of shape [T, N]; NaN rows where undefined.
    """
    mean = np.full(returns.shape, np.nan, dtype=np.float64)
    sd = np.full(returns.shape, np.nan, dtype=np.float64)
    for t in range(window - 1, returns.shape[0]):
        mean[t], sd[t] = row_stats(window_corr(returns[t - window + 1:t + 1]))
    return mean, sd


def pooled_identity(window: np.ndarray) -> np.ndarray:
    """Mean correlation via the pooled form q_i . mean_{j != i} q_j (unit test reference)."""
    centred = window - window.mean(axis=0, keepdims=True)
    q = centred / np.sqrt((centred ** 2).sum(axis=0))
    total = q.sum(axis=1, keepdims=True)
    n = window.shape[1]
    return ((q * (total - q)).sum(axis=0)) / (n - 1)


def ewma_mean_corr(returns: np.ndarray, decay: float, warmup: int) -> np.ndarray:
    """Mean off-diagonal correlation from an exponentially weighted covariance.

    The weighted mean m and covariance S are updated on every date with
    m <- decay * m + (1 - decay) * r and
    S <- decay * S + (1 - decay) * (r - m_prev)(r - m_prev)^T, started from the
    sample mean and covariance of the first ``warmup`` dates. Dates before the
    warm-up ends, and all dates from the first missing return onward until
    ``warmup`` clean dates have re-accumulated, are NaN.

    Args:
        returns: Raw decimal returns, shape [T, N].
        decay: Weight on the previous estimate, in (0, 1).
        warmup: Number of initial dates used to start the recursion.

    Returns:
        Array [T, N]: mean over j != i of the weighted correlation at each date.
    """
    t_len, n = returns.shape
    out = np.full(returns.shape, np.nan, dtype=np.float64)
    start = 0
    while start + warmup <= t_len:
        block = returns[start:start + warmup]
        if not np.isfinite(block).all():
            start += int(np.flatnonzero(~np.isfinite(block).all(axis=1))[-1]) + 1
            continue
        m = block.mean(axis=0)
        s = np.cov(block, rowvar=False, bias=True)
        t = start + warmup - 1
        while True:
            d = np.sqrt(np.diag(s))
            if (d > 0).all():
                corr = np.clip(s / np.outer(d, d), -1.0, 1.0)
                out[t] = (corr.sum(axis=1) - 1.0) / (n - 1)
            t += 1
            if t >= t_len or not np.isfinite(returns[t]).all():
                break
            dev = returns[t] - m
            s = decay * s + (1.0 - decay) * np.outer(dev, dev)
            m = decay * m + (1.0 - decay) * returns[t]
        start = t + 1
    return out
