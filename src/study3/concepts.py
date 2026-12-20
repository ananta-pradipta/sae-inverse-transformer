"""The five concept proxies of Study 3 (Revision 3 plan, Section 3).

All proxies use raw decimal returns through the forecast origin t, inside the
60-day input window, with the population RMS conventions of Study 2.

    T1  log RMS of the trailing 20 returns
    T2  share of the trailing 20-day squared returns that comes from negative days
    T3  T1 minus the log RMS of the trailing 60 returns
    C1  mean trailing 60-day Pearson correlation with the 48 other industries
    C2  population standard deviation of those 48 correlations

``H20`` (the 20-day counterpart of C1) is computed for the forecasting
baselines only and is not a concept.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.study2.concepts import _trailing_sum
from src.study3.targets import trailing_corr_stats

CONCEPTS: list[str] = ["T1", "T2", "T3", "C1", "C2"]
OWN_HISTORY: list[str] = ["T1", "T2", "T3"]
CROSS_VARIABLE: list[str] = ["C1", "C2"]


def compute_proxies(returns: np.ndarray, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute the five proxies and the baseline-only statistic ``H20``.

    Args:
        returns: Raw decimal returns, shape [T, N]; NaN for missing.
        cfg: The ``concepts`` block: ``window`` (20), ``long_window`` (60),
            ``log_eps``, ``ratio_eps``.

    Returns:
        Proxy name to array [T, N]; NaN wherever an ingredient is undefined.
    """
    w, long_w = cfg["window"], cfg["long_window"]
    sq = returns ** 2
    total = _trailing_sum(sq, w)
    t1 = np.log(np.sqrt(total / w) + cfg["log_eps"])
    t2 = _trailing_sum(sq * (returns < 0), w) / (total + cfg["ratio_eps"])
    long_vol = np.log(np.sqrt(_trailing_sum(sq, long_w) / long_w) + cfg["log_eps"])
    c1, c2 = trailing_corr_stats(returns, long_w)
    h20, _ = trailing_corr_stats(returns, w)
    return {"T1": t1, "T2": t2, "T3": t1 - long_vol, "C1": c1, "C2": c2, "H20": h20}


def relative(values: np.ndarray) -> np.ndarray:
    """Remove the cross-sectional mean on each date (Revision 4 definition of C1)."""
    return values - values.mean(axis=1, keepdims=True)


def controls_for(concept: str, proxies: dict[str, np.ndarray], idx: np.ndarray,
                 extra: tuple[str, ...] = ()) -> list[np.ndarray] | None:
    """Control proxies for the conditional score of a cross-variable concept.

    Args:
        concept: Concept name.
        proxies: All proxies [T, N].
        idx: Origin rows.
        extra: Additional control names (for example ``("C1",)`` for C2).

    Returns:
        ``None`` for the own-history concepts, else the list of controls.
    """
    if concept in OWN_HISTORY:
        return None
    return [proxies[c][idx] for c in OWN_HISTORY + list(extra)]
