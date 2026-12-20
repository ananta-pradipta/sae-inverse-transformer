"""Classical volatility baselines and forecast metrics.

Every baseline forecasts the five-day RMS return in decimal units from
information available through the origin t, on the same origins as the
neural models.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.concepts import trailing_rms
from src.data import Prepared


def persistence(returns: np.ndarray) -> np.ndarray:
    """Trailing five-day RMS return, sqrt(mean(r[t-4:t+1] ** 2))."""
    return trailing_rms(returns, 5)


def historical_vol(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """Trailing ``window``-day RMS return."""
    return trailing_rms(returns, window)


def ewma(returns: np.ndarray, lam: float, init_obs: int = 20) -> np.ndarray:
    """Exponentially weighted volatility, v_t = lam * v_(t-1) + (1 - lam) * r_t^2.

    The state is initialised from the mean squared return of the first
    ``init_obs`` observations and updated with observed returns only; a
    missing return leaves the state unchanged.

    Args:
        returns: Raw decimal returns, shape [T, N], starting at the training start.
        lam: Decay parameter.
        init_obs: Number of initial observations used for initialisation.

    Returns:
        Forecasts sqrt(v_t), shape [T, N]; NaN before initialisation completes.
    """
    t_len, n = returns.shape
    out = np.full((t_len, n), np.nan)
    state = np.nanmean(returns[:init_obs] ** 2, axis=0)
    for t in range(init_obs, t_len):
        sq = returns[t] ** 2
        state = np.where(np.isfinite(sq), lam * state + (1 - lam) * sq, state)
        out[t] = np.sqrt(state)
    return out


def _trailing_mean_sq(returns: np.ndarray, window: int) -> np.ndarray:
    return trailing_rms(returns, window) ** 2


def har(prep: Prepared, windows: list[int]) -> np.ndarray:
    """HAR-style per-industry ordinary least squares on trailing mean squared returns.

    The regressand is the next-five-day mean squared return; regressors are
    trailing mean squared returns over ``windows`` days plus an intercept.
    Coefficients are fitted on training origins only. Forecast variance is
    clipped at 1e-12 before the square root.

    Args:
        prep: The prepared dataset.
        windows: Trailing window lengths, for example [1, 5, 22].

    Returns:
        Forecasts of shape [T, N] in decimal volatility units.
    """
    feats = np.stack([_trailing_mean_sq(prep.returns, w) for w in windows], axis=-1)  # [T,N,F]
    y_var = prep.targets ** 2
    train = prep.origins["train"]
    out = np.full_like(prep.targets, np.nan)
    for i in range(prep.returns.shape[1]):
        x = np.column_stack([np.ones(len(train)), feats[train, i]])
        ok = np.isfinite(x).all(axis=1) & np.isfinite(y_var[train, i])
        coef, *_ = np.linalg.lstsq(x[ok], y_var[train, i][ok], rcond=None)
        full = np.column_stack([np.ones(feats.shape[0]), feats[:, i]])
        out[:, i] = np.sqrt(np.clip(full @ coef, 1e-12, None))
    return out


def forecast_metrics(y: np.ndarray, yhat: np.ndarray, y_ref: np.ndarray) -> dict[str, Any]:
    """Pooled and per-industry forecast metrics in decimal volatility units.

    Args:
        y: Targets, shape [T, N].
        yhat: Forecasts, shape [T, N].
        y_ref: Five-day persistence forecasts, shape [T, N].

    Returns:
        Dictionary with pooled RMSE, MAE, out-of-sample R^2 relative to
        persistence, and the per-industry RMSE and MAE arrays.
    """
    err, ref = y - yhat, y - y_ref
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "oos_r2_vs_persistence": float(1.0 - np.sum(err ** 2) / np.sum(ref ** 2)),
        "rmse_per_industry": np.sqrt(np.mean(err ** 2, axis=0)),
        "mae_per_industry": np.mean(np.abs(err), axis=0),
    }


def classical_forecasts(prep: Prepared, cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute all classical baseline forecasts over the full date index.

    The EWMA decay is chosen by validation RMSE among the configured candidates.

    Args:
        prep: The prepared dataset.
        cfg: The ``baselines`` configuration block.

    Returns:
        A tuple of (forecast name to array [T, N], selection notes).
    """
    val = prep.origins["val"]
    y_val = prep.targets[val]
    candidates = {lam: ewma(prep.returns, lam, cfg["ewma_init_obs"]) for lam in cfg["ewma_lambdas"]}
    val_rmse = {lam: float(np.sqrt(np.mean((y_val - f[val]) ** 2))) for lam, f in candidates.items()}
    best = min(val_rmse, key=lambda k: (val_rmse[k], k))
    forecasts = {
        "persistence": persistence(prep.returns),
        "historical_vol": historical_vol(prep.returns, cfg["hist_window"]),
        "ewma": candidates[best],
        "har": har(prep, cfg["har_windows"]),
    }
    return forecasts, {"ewma_lambda": best, "ewma_val_rmse": val_rmse}
