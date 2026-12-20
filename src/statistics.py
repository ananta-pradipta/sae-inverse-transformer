"""Association statistics, moving-block bootstrap, and Holm correction.

Time dependence is handled by resampling whole forecast-origin dates in
contiguous blocks; industries on a date are always resampled jointly. No
independent-and-identically-distributed correlation p-values are used.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import rankdata


def _column_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation along axis -2 for matching columns; NaN if degenerate."""
    a = a - a.mean(axis=-2, keepdims=True)
    b = b - b.mean(axis=-2, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=-2) * (b ** 2).sum(axis=-2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (a * b).sum(axis=-2) / den, np.nan)


def per_industry_spearman(f: np.ndarray, c: np.ndarray, eligible: np.ndarray,
                          min_obs: int) -> np.ndarray:
    """Spearman correlation of a feature with a proxy within each industry over time.

    Args:
        f: Feature values, shape [..., T, N] (leading axes are batch axes).
        c: Proxy values, shape [..., T, N] or [T, N]; NaN marks undefined rows.
        eligible: Boolean mask [N] of industries for which the concept is defined.
        min_obs: Minimum number of valid observations per industry.

    Returns:
        Correlations of shape [..., N]; NaN for ineligible industries, too few
        observations, or zero variance in either series.
    """
    c = np.broadcast_to(c, f.shape)
    out = np.full(f.shape[:-2] + (f.shape[-1],), np.nan)
    cols = np.flatnonzero(eligible)
    if cols.size == 0:
        return out
    f_e, c_e = f[..., cols], c[..., cols]
    if np.isfinite(c_e).all() and np.isfinite(f_e).all():
        if f.shape[-2] >= min_obs:
            out[..., cols] = _column_corr(rankdata(f_e, axis=-2), rankdata(c_e, axis=-2))
        return out
    flat_f = f_e.reshape(-1, f.shape[-2], cols.size)
    flat_c = c_e.reshape(-1, f.shape[-2], cols.size)
    res = np.full((flat_f.shape[0], cols.size), np.nan)
    for b in range(flat_f.shape[0]):
        for j in range(cols.size):
            ok = np.isfinite(flat_f[b, :, j]) & np.isfinite(flat_c[b, :, j])
            if ok.sum() >= min_obs:
                res[b, j] = _column_corr(rankdata(flat_f[b, ok, j])[:, None],
                                         rankdata(flat_c[b, ok, j])[:, None])[0]
    out[..., cols] = res.reshape(f.shape[:-2] + (cols.size,))
    return out


def aggregate_association(rho: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-industry correlations with the fixed zero-contribution rule.

    Invalid correlations contribute zero and the divisor is the full eligible
    industry set, so small coverage is not rewarded.

    Args:
        rho: Per-industry correlations, shape [..., N].
        eligible: Boolean mask [N] of the concept's eligible industries.

    Returns:
        A tuple of (unweighted mean signed correlation, coverage fraction).
    """
    cols = np.flatnonzero(eligible)
    sub = rho[..., cols]
    valid = np.isfinite(sub)
    score = np.where(valid, sub, 0.0).sum(axis=-1) / max(cols.size, 1)
    return score, valid.mean(axis=-1) if cols.size else np.zeros(sub.shape[:-1])


def association(f: np.ndarray, c: np.ndarray, eligible: np.ndarray, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate within-industry Spearman association (see the two helpers above)."""
    return aggregate_association(per_industry_spearman(f, c, eligible, min_obs), eligible)


def partial_association(f: np.ndarray, c: np.ndarray, controls: list[np.ndarray],
                        eligible: np.ndarray, min_obs: int) -> tuple[float, float]:
    """Within-industry partial Spearman association, aggregated like ``association``.

    Within each industry the feature, the proxy, and the control proxies are
    rank-transformed; the feature and proxy ranks are residualised on the
    control ranks by least squares, and the residuals are correlated. This is
    a descriptive diagnostic of plausible confounds, not a causal adjustment.

    Args:
        f: Feature values, shape [T, N].
        c: Proxy values, shape [T, N].
        controls: Control proxies, each of shape [T, N].
        eligible: Boolean mask [N] of the concept's eligible industries.
        min_obs: Minimum number of valid observations per industry.

    Returns:
        A tuple of (unweighted mean signed partial correlation with zero for
        invalid industries, coverage fraction).
    """
    rho = np.full(f.shape[1], np.nan)
    for i in np.flatnonzero(eligible):
        cols = [f[:, i], c[:, i]] + [k[:, i] for k in controls]
        ok = np.all([np.isfinite(v) for v in cols], axis=0)
        if ok.sum() < min_obs:
            continue
        ranks = [rankdata(v[ok]) for v in cols]
        design = np.column_stack([np.ones(ok.sum())] + ranks[2:])
        res_f = ranks[0] - design @ np.linalg.lstsq(design, ranks[0], rcond=None)[0]
        res_c = ranks[1] - design @ np.linalg.lstsq(design, ranks[1], rcond=None)[0]
        if res_f.std() > 1e-9 and res_c.std() > 1e-9:
            rho[i] = np.corrcoef(res_f, res_c)[0, 1]
    score, coverage = aggregate_association(rho, eligible)
    return float(score), float(coverage)


def block_bootstrap_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap indices over ordered forecast origins.

    Args:
        n: Number of ordered origins.
        block: Block length in origins.
        n_boot: Number of resamples.
        seed: Statistical seed.

    Returns:
        Integer array [n_boot, n]; each row concatenates contiguous blocks with
        uniformly drawn start positions and is truncated to length n.
    """
    block = min(block, n)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)
    return idx[:, :n]


def bootstrap_summary(theta_obs: float, theta_boot: np.ndarray) -> dict[str, float]:
    """Percentile interval and centred one-sided p-value for a positive effect.

    p = (1 + count((theta_boot - theta_obs) >= theta_obs)) / (B + 1), which
    tests the null of zero against a positive alternative.
    """
    boot = theta_boot[np.isfinite(theta_boot)]
    if boot.size == 0 or not np.isfinite(theta_obs):
        return {"estimate": theta_obs, "ci_low": np.nan, "ci_high": np.nan, "p_raw": 1.0,
                "n_boot_valid": 0, "invalid_resample_frac": 1.0}
    return {
        "estimate": float(theta_obs),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "p_raw": float((1 + np.sum((boot - theta_obs) >= theta_obs)) / (boot.size + 1)),
        "n_boot_valid": int(boot.size),
        "invalid_resample_frac": float(1.0 - boot.size / theta_boot.size),
    }


def bootstrap_statistic(stat: Callable[[np.ndarray], np.ndarray], n: int, block: int,
                        n_boot: int, seed: int, chunk: int = 100) -> tuple[float, np.ndarray]:
    """Evaluate a statistic on the original sample and on block resamples.

    Args:
        stat: Function mapping index arrays [b, n] to statistics [b].
        n: Number of ordered origins.
        block: Block length.
        n_boot: Number of resamples.
        seed: Statistical seed.
        chunk: Resamples evaluated per call.

    Returns:
        A tuple of (observed statistic, bootstrap statistics [n_boot]).
    """
    obs = float(stat(np.arange(n)[None, :])[0])
    idx = block_bootstrap_indices(n, block, n_boot, seed)
    boot = np.concatenate([stat(idx[s:s + chunk]) for s in range(0, n_boot, chunk)])
    return obs, boot


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN inputs are treated as 1)."""
    p = np.array([1.0 if (v is None or not np.isfinite(v)) else v for v in p_values], dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()
