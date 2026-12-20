"""Concept readouts from representation coordinates (protocol_v2, Section 6.2).

Coordinates are ranked on training rows by within-industry Spearman
association with a proxy (conditional on the own-history proxies for the
cross-variable concepts). A k-sparse readout is an ordinary least squares map
from the top k ranked coordinates to the within-industry standardised proxy,
fitted on training rows only. Nothing is fitted on validation or test.

Amendment B3 adds ``residual_greedy_readouts`` for the cross-variable
concepts: the readout is fitted to the part of the proxy that the own-history
controls do not explain, with greedy forward selection of the coordinates.
The evaluation score is unchanged.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.stats import rankdata

from src.statistics import aggregate_association, association, partial_association


def _center(a: np.ndarray) -> np.ndarray:
    return a - a.mean(axis=0, keepdims=True)


def _corr_cols(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of every column of ``a`` [T, M] with the vector ``b`` [T]; NaN if degenerate."""
    a, b = _center(a), b - b.mean()
    den = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, (a * b[:, None]).sum(axis=0) / den, np.nan)


def rank_coordinates(features: np.ndarray, proxy: np.ndarray, eligible: np.ndarray,
                     controls: Optional[list[np.ndarray]], min_obs: int,
                     allowed: Optional[np.ndarray] = None,
                     rank_cache: Optional[dict[Any, np.ndarray]] = None) -> dict[str, Any]:
    """Rank coordinates by mean within-industry (partial) Spearman association.

    Args:
        features: Coordinates on training rows, shape [T, N, M].
        proxy: Proxy on the same rows, shape [T, N].
        eligible: Boolean mask [N] of industries for which the concept is defined.
        controls: Optional control proxies [T, N]; if given, feature and proxy
            ranks are residualised on the control ranks within each industry.
        min_obs: Minimum valid observations per industry.
        allowed: Optional boolean mask [M] of coordinates that may be ranked.
        rank_cache: Optional dictionary reused across calls on the same
            ``features`` array; it stores the per-industry feature ranks, which
            do not depend on the proxy. It changes speed only, not results.

    Returns:
        ``scores`` [M] (signed mean association, zero for invalid industries,
        NaN for coordinates that are not allowed) and ``order`` (allowed
        coordinates by decreasing absolute score, ties to the lower index).
    """
    t_len, n, m = features.shape
    rho = np.full((n, m), np.nan)
    for i in np.flatnonzero(eligible):
        cols = [proxy[:, i]] + [c[:, i] for c in (controls or [])]
        ok = np.all([np.isfinite(v) for v in cols], axis=0)
        if ok.sum() < min_obs:
            continue
        key = (i, ok.tobytes()) if rank_cache is not None else None
        if key is not None and key in rank_cache:
            f_r = rank_cache[key]
        else:
            f_r = rankdata(features[ok, i, :], axis=0)
            if key is not None:
                rank_cache[key] = f_r
        c_r = rankdata(cols[0][ok])
        if controls:
            design = np.column_stack([np.ones(ok.sum())] + [rankdata(v[ok]) for v in cols[1:]])
            pinv = np.linalg.pinv(design)
            f_r = f_r - design @ (pinv @ f_r)
            c_r = c_r - design @ (pinv @ c_r)
        rho[i] = _corr_cols(f_r, c_r)
    n_eligible = max(int(eligible.sum()), 1)
    scores = np.where(np.isfinite(rho), rho, 0.0).sum(axis=0) / n_eligible
    if allowed is not None:
        scores = np.where(allowed, scores, np.nan)
    candidates = np.flatnonzero(np.isfinite(scores))
    order = candidates[np.lexsort((candidates, -np.abs(scores[candidates])))]
    return {"scores": scores, "order": order}


def standardise_proxy(proxy: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardise a proxy within industry with fixed training statistics."""
    return (proxy - mean) / np.where(std > 0, std, 1.0)


def fit_linear(features: np.ndarray, target: np.ndarray, eligible: np.ndarray,
               ridge: float = 0.0) -> dict[str, np.ndarray]:
    """Least squares (optionally ridge) readout on pooled eligible training rows.

    Args:
        features: Coordinates, shape [T, N, k].
        target: Standardised proxy, shape [T, N].
        eligible: Boolean mask [N].
        ridge: Ridge strength relative to the mean coordinate variance; 0 is
            ordinary least squares (with a tiny jitter for stability).

    Returns:
        ``coef`` [k], ``intercept`` (scalar array), and ``mean`` [k].
    """
    x = features[:, eligible, :].reshape(-1, features.shape[-1]).astype(np.float64)
    y = target[:, eligible].reshape(-1)
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x, y = x[ok], y[ok]
    mean = x.mean(axis=0)
    xc = x - mean
    gram = xc.T @ xc
    lam = (ridge if ridge > 0 else 1e-10) * np.trace(gram) / max(gram.shape[0], 1)
    coef = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), xc.T @ (y - y.mean()))
    return {"coef": coef, "intercept": np.asarray(y.mean()), "mean": mean}


def apply_linear(features: np.ndarray, fit: dict[str, np.ndarray]) -> np.ndarray:
    """Apply a fitted readout; returns [T, N]."""
    return (features.astype(np.float64) - fit["mean"]) @ fit["coef"] + float(fit["intercept"])


def score(readout: np.ndarray, proxy: np.ndarray, eligible: np.ndarray, min_obs: int,
          controls: Optional[list[np.ndarray]] = None) -> float:
    """Mean within-industry Spearman association (partial if ``controls`` is given)."""
    if controls:
        return partial_association(readout, proxy, controls, eligible, min_obs)[0]
    return float(association(readout, proxy, eligible, min_obs)[0])


def partial_stat(readout: np.ndarray, proxy: np.ndarray, controls: list[np.ndarray],
                 eligible: np.ndarray, min_obs: int):
    """Bootstrap statistic: conditional association recomputed on resampled dates.

    Returns:
        A function mapping index arrays [b, T] to statistics [b].
    """
    def stat(idx: np.ndarray) -> np.ndarray:
        return np.array([partial_association(readout[r], proxy[r], [c[r] for c in controls],
                                             eligible, min_obs)[0] for r in idx])
    return stat


def sparse_readouts(train_f: np.ndarray, proxy_train: np.ndarray, eligible: np.ndarray,
                    controls_train: Optional[list[np.ndarray]], ks: list[int], min_obs: int,
                    allowed: Optional[np.ndarray] = None, ridge_all: float = 1e-3,
                    rank_cache: Optional[dict[Any, np.ndarray]] = None) -> dict[str, Any]:
    """Rank coordinates and fit the k-sparse and whole-code readouts on training rows.

    Args:
        train_f: Training coordinates, shape [T, N, M].
        proxy_train: Training proxy, shape [T, N].
        eligible: Boolean mask [N].
        controls_train: Control proxies for conditional ranking, or None.
        ks: Readout sizes.
        min_obs: Minimum valid observations per industry.
        allowed: Optional mask [M] of eligible coordinates.
        ridge_all: Ridge strength of the whole-code reference readout.
        rank_cache: Optional per-industry feature-rank cache (see ``rank_coordinates``).

    Returns:
        ``order``, ``scores``, proxy ``mean`` and ``std`` per industry,
        ``fits`` keyed by k (and "all"), ``top1`` index and ``sign``; ``None``
        entries if no coordinate is eligible.
    """
    ranking = rank_coordinates(train_f, proxy_train, eligible, controls_train, min_obs, allowed,
                               rank_cache)
    mean, std = np.nanmean(proxy_train, axis=0), np.nanstd(proxy_train, axis=0)
    mean, std = np.where(np.isfinite(mean), mean, 0.0), np.where(np.isfinite(std), std, 1.0)
    target = standardise_proxy(proxy_train, mean, std)
    order = ranking["order"]
    out: dict[str, Any] = {"order": order, "scores": ranking["scores"], "mean": mean, "std": std,
                           "fits": {}, "top1": None, "sign": None}
    if order.size == 0:
        return out
    out["top1"] = int(order[0])
    out["sign"] = int(np.sign(ranking["scores"][order[0]]) or 1)
    for k in ks:
        cols = order[:k]
        out["fits"][k] = {"cols": cols, **fit_linear(train_f[:, :, cols], target, eligible)}
    cols = order if allowed is not None else np.arange(train_f.shape[-1])
    out["fits"]["all"] = {"cols": cols, **fit_linear(train_f[:, :, cols], target, eligible, ridge_all)}
    return out


def _residual_moments(train_f: np.ndarray, proxy: np.ndarray, controls: list[np.ndarray],
                      eligible: np.ndarray, min_obs: int, cols: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, int]:
    """Second moments of control-residualised coordinates and proxy on training rows.

    Within each eligible industry the proxy and the controls are rank
    transformed; the proxy ranks are residualised on an intercept and the
    control ranks and scaled to unit standard deviation; the coordinates (in
    their own units) are residualised on the same design. Rows are pooled over
    industries.

    Args:
        train_f: Training coordinates, shape [T, N, M].
        proxy: Training proxy, shape [T, N].
        controls: Control proxies, each [T, N].
        eligible: Boolean mask [N].
        min_obs: Minimum valid observations per industry.
        cols: Indices of the candidate coordinates.

    Returns:
        ``gram`` [m, m] (sum of products of residualised coordinates), ``xty``
        [m] (products with the residualised proxy), and the pooled row count.
    """
    m = len(cols)
    gram, xty, n_rows = np.zeros((m, m)), np.zeros(m), 0
    for i in np.flatnonzero(eligible):
        vecs = [proxy[:, i]] + [c[:, i] for c in controls]
        ok = np.all([np.isfinite(v) for v in vecs], axis=0)
        if ok.sum() < min_obs:
            continue
        design = np.column_stack([np.ones(ok.sum())] + [rankdata(v[ok]) for v in vecs[1:]])
        pinv = np.linalg.pinv(design)
        y = rankdata(vecs[0][ok])
        y = y - design @ (pinv @ y)
        sd = y.std()
        if sd <= 1e-9:
            continue
        y = y / sd
        x = train_f[ok, i, :][:, cols].astype(np.float64)
        x = x - design @ (pinv @ x)
        gram += x.T @ x
        xty += x.T @ y
        n_rows += int(ok.sum())
    return gram, xty, n_rows


def greedy_order(gram: np.ndarray, xty: np.ndarray, n_steps: int, tol: float = 1e-10) -> list[int]:
    """Greedy forward selection (orthogonal matching pursuit) from second moments.

    Coordinates are scaled to unit root mean square. At each step the
    coordinate with the largest absolute product with the current residual is
    added (ties to the lower index) and the least-squares fit on the selected
    set is recomputed.

    Args:
        gram: Sum of products of the coordinates, shape [m, m].
        xty: Products of the coordinates with the target, shape [m].
        n_steps: Maximum number of coordinates to select.
        tol: Coordinates with a smaller scaled product are not added.

    Returns:
        Positions (into the candidate list) in order of selection; shorter
        than ``n_steps`` if no usable coordinate remains.
    """
    scale = np.sqrt(np.clip(np.diag(gram), 0.0, None))
    usable = scale > 1e-12 * max(float(scale.max(initial=0.0)), 1e-300)
    safe = np.where(usable, scale, 1.0)
    g, b = gram / np.outer(safe, safe), xty / safe
    norm = max(float(np.abs(b[usable]).max(initial=0.0)), 1e-300)
    chosen: list[int] = []
    for _ in range(min(n_steps, int(usable.sum()))):
        resid = b.copy()
        if chosen:
            sub = g[np.ix_(chosen, chosen)] + 1e-10 * np.eye(len(chosen))
            resid = b - g[:, chosen] @ np.linalg.solve(sub, b[chosen])
        score = np.abs(resid)
        score[~usable] = -np.inf
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        if not np.isfinite(score[j]) or score[j] <= tol * norm:
            break
        chosen.append(j)
    return chosen


def residual_greedy_readouts(train_f: np.ndarray, proxy_train: np.ndarray, eligible: np.ndarray,
                             controls_train: list[np.ndarray], ks: list[int], min_obs: int,
                             allowed: Optional[np.ndarray] = None, ridge_all: float = 1e-3,
                             rank_cache: Optional[dict[Any, np.ndarray]] = None) -> dict[str, Any]:
    """Conditional readouts of amendment B3, fitted on training rows only.

    The registered conditional ranking is kept (``order``, ``scores``,
    ``top1``, ``sign``; the intervention plan uses these). The k-sparse
    readouts are refitted: the target is the within-industry rank of the proxy
    residualised on the ranks of the controls, the coordinates are
    residualised on the same design, the k coordinates are chosen by greedy
    forward selection, and the coefficients are ordinary least squares on the
    chosen set. The whole-code reference is a ridge fit to the same target.
    Stored coefficients apply to raw coordinates, so the registered evaluation
    score (which residualises the readout within the evaluation split) is
    used without change.

    Args:
        train_f: Training coordinates, shape [T, N, M].
        proxy_train: Training proxy, shape [T, N].
        eligible: Boolean mask [N].
        controls_train: Control proxies (required).
        ks: Readout sizes.
        min_obs: Minimum valid observations per industry.
        allowed: Optional mask [M] of eligible coordinates.
        ridge_all: Ridge strength of the whole-code reference readout.
        rank_cache: Optional per-industry feature-rank cache for the ranking.

    Returns:
        The dictionary of ``sparse_readouts`` with refitted ``fits`` and the
        additional key ``greedy`` (selected coordinates in order).
    """
    ranking = rank_coordinates(train_f, proxy_train, eligible, controls_train, min_obs, allowed,
                               rank_cache)
    order = ranking["order"]
    out: dict[str, Any] = {"order": order, "scores": ranking["scores"], "mean": None, "std": None,
                           "fits": {}, "top1": None, "sign": None, "greedy": [],
                           "fit_rule": "residual_greedy"}
    cols = order if allowed is not None else np.arange(train_f.shape[-1])
    if order.size:
        out["top1"] = int(order[0])
        out["sign"] = int(np.sign(ranking["scores"][order[0]]) or 1)
    if len(cols) == 0:
        return out
    cols = np.sort(np.asarray(cols))
    gram, xty, n_rows = _residual_moments(train_f, proxy_train, controls_train, eligible, min_obs, cols)
    if n_rows == 0:
        return out
    zero = np.zeros(1)

    def packed(pos: list[int] | np.ndarray, coef: np.ndarray) -> dict[str, Any]:
        return {"cols": cols[np.asarray(pos, dtype=np.int64)], "coef": coef,
                "intercept": np.asarray(0.0), "mean": np.zeros(len(coef)) if len(coef) else zero}

    chosen = greedy_order(gram, xty, max(ks, default=0))
    out["greedy"] = [int(cols[j]) for j in chosen]
    for k in ks:
        if k > len(chosen):
            continue
        pos = chosen[:k]
        sub = gram[np.ix_(pos, pos)]
        lam = 1e-10 * np.trace(sub) / k
        out["fits"][k] = packed(pos, np.linalg.solve(sub + lam * np.eye(k), xty[pos]))
    lam = ridge_all * np.trace(gram) / len(cols)
    out["fits"]["all"] = packed(np.arange(len(cols)),
                                np.linalg.solve(gram + lam * np.eye(len(cols)), xty))
    return out


def readout_values(features: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    """Evaluate a stored readout on coordinates [T, N, M]; returns [T, N]."""
    return apply_linear(features[:, :, fit["cols"]], fit)


def mean_aggregate(rho: np.ndarray, eligible: np.ndarray) -> float:
    """Convenience wrapper around the fixed zero-contribution aggregation."""
    return float(aggregate_association(rho, eligible)[0])
