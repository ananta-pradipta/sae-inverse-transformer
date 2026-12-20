"""Forecasting references for the mean-future-correlation target (Study 3).

Every choice (EWMA decay, ridge penalty) is made on a chronological holdout
inside the training origins: the first part fits, the last ``inner_frac`` of
the training origins scores, and ``horizon`` origins between them are purged
so that no fitting label overlaps a scoring label. Validation data are never
used for a choice.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data import Prepared
from src.study3.targets import ewma_mean_corr


def inner_split(train: np.ndarray, frac: float, purge: int) -> tuple[np.ndarray, np.ndarray]:
    """Split training origins chronologically into fit and score parts with a purge gap."""
    n_score = max(int(round(len(train) * frac)), 1)
    fit, score = train[:len(train) - n_score - purge], train[len(train) - n_score:]
    if len(fit) == 0:
        raise ValueError("Training set too short for the inner chronological split.")
    return fit, score


def _mse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(((y - pred) ** 2).mean())


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    """Ridge regression on standardised columns; the objective is the mean squared
    error plus ``alpha`` times the squared norm of the standardised coefficients."""
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    z = (x - mean) / sd
    gram = z.T @ z / len(z)
    coef = np.linalg.solve(gram + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()) / len(z))
    return {"mean": mean, "sd": sd, "coef": coef, "intercept": np.asarray(y.mean())}


def apply_ridge(x: np.ndarray, fit: dict[str, np.ndarray]) -> np.ndarray:
    """Apply a fitted ridge model to features [..., p]."""
    return ((x - fit["mean"]) / fit["sd"]) @ fit["coef"] + float(fit["intercept"])


def _centre(a: np.ndarray) -> np.ndarray:
    return a - a.mean(axis=1, keepdims=True)


def reference_forecasts(prep: Prepared, proxies: dict[str, np.ndarray], cfg: dict[str, Any],
                        relative: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute all non-neural reference forecasts for every date.

    Args:
        prep: The prepared dataset.
        proxies: Concept proxies and ``H20`` [T, N].
        cfg: The ``baselines`` block: ``ewma_decays``, ``ewma_warmup``,
            ``ridge_alphas``, ``inner_frac``.
        relative: If True the target is relative to its cross-sectional mean,
            and the persistence, exponentially weighted, and ridge correlation
            statistics have their cross-sectional mean removed on each date.

    Returns:
        Forecast name to array [T, N] (NaN where undefined), and a record of
        the training-internal choices.
    """
    tr = prep.origins["train"]
    fit_idx, score_idx = inner_split(tr, cfg["inner_frac"], prep.horizon)
    y = prep.targets
    adjust = _centre if relative else (lambda a: a)
    proxies = {**proxies, "H20": adjust(proxies["H20"]), "C1": adjust(proxies["C1"])}
    out: dict[str, np.ndarray] = {
        "train_mean": np.broadcast_to(y[tr].mean(axis=0), y.shape).copy(),
        "train_mean_pooled": np.full(y.shape, y[tr].mean()),
        "persistence_20": proxies["H20"], "persistence_60": proxies["C1"],
    }
    ewma = {d: adjust(ewma_mean_corr(prep.returns, d, cfg["ewma_warmup"])) for d in cfg["ewma_decays"]}
    ewma_inner = {d: _mse(y[score_idx], v[score_idx]) for d, v in ewma.items()}
    decay = min(ewma_inner, key=lambda d: (ewma_inner[d], d))
    out["ewma"] = ewma[decay]
    feature_sets = {
        "ridge_own": ["T1", "T2", "T3"],
        "ridge_context": ["H20", "C1", "EWMA", "C2", "T1", "T2", "T3"],
    }
    source = {**proxies, "EWMA": ewma[decay]}
    record: dict[str, Any] = {"relative": relative, "ewma_decay": decay, "ewma_inner_mse": {str(k): v for k, v in ewma_inner.items()},
                              "inner_fit_origins": int(len(fit_idx)), "inner_score_origins": int(len(score_idx)),
                              "feature_sets": feature_sets}
    for name, cols in feature_sets.items():
        design = np.stack([source[c] for c in cols], axis=-1)
        if not np.isfinite(design[tr]).all():
            raise ValueError(f"Non-finite baseline features on training origins for {name}.")
        flat = lambda idx: (design[idx].reshape(-1, len(cols)), y[idx].reshape(-1))
        inner = {a: _mse(flat(score_idx)[1], apply_ridge(flat(score_idx)[0], fit_ridge(*flat(fit_idx), a)))
                 for a in cfg["ridge_alphas"]}
        alpha = min(inner, key=lambda a: (inner[a], a))
        out[name] = apply_ridge(design, fit_ridge(*flat(tr), alpha))
        record[name] = {"alpha": alpha, "inner_mse": {str(k): v for k, v in inner.items()}}
    return out, record
