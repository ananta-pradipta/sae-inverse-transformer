"""Validation-only feature discovery and frozen control selection.

Functions here receive validation arrays only. The pipeline passes a locked
store, so nothing in this module can read held-out test data.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.statistics import association


def concept_industry_mask(concept: str, group_ids: np.ndarray) -> np.ndarray:
    """Fixed mask of industries for which a concept is defined.

    C2 is defined only for members of a fixed group; every other primary
    concept is defined for all industries. The mask never depends on data.
    """
    if concept == "C2":
        return group_ids >= 0
    return np.ones(group_ids.shape[0], dtype=bool)


def candidate_eligibility(features: np.ndarray, proxy: np.ndarray, eligible: np.ndarray,
                          apply_active_rule: bool, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Decide which coordinates may be candidates for a concept.

    A coordinate must be finite and nonconstant on the eligible validation
    rows. Sparse features must additionally be active (positive) in at least
    ``min_active`` and at most ``max_active`` of those rows.

    Args:
        features: Validation features, shape [T, N, p].
        proxy: Validation proxy, shape [T, N].
        eligible: Eligible-industry mask [N].
        apply_active_rule: Whether the activation-rate rule applies.
        cfg: The ``selection`` configuration block.

    Returns:
        A tuple of (eligibility mask [p], activation rate [p]).
    """
    rows = np.isfinite(proxy) & eligible[None, :]
    sub = features[rows]  # [R, p]
    ok = np.isfinite(sub).all(axis=0) & (sub.std(axis=0) > 0)
    rate = (sub > 0).mean(axis=0)
    if apply_active_rule:
        ok &= (rate >= cfg["min_active"]) & (rate <= cfg["max_active"])
    return ok, rate


def select_candidate(features: np.ndarray, proxy: np.ndarray, eligible: np.ndarray,
                     apply_active_rule: bool, cfg: dict[str, Any]) -> dict[str, Any]:
    """Select one candidate coordinate for a concept on validation data.

    The score of coordinate j is the unweighted mean over eligible industries
    of the signed within-industry Spearman correlation with the proxy, with a
    fixed zero contribution for invalid correlations. The candidate maximises
    the absolute score; exact ties go to the lower index. The orientation is
    the sign of the validation score and is frozen.

    Args:
        features: Validation features, shape [T, N, p].
        proxy: Validation proxy, shape [T, N].
        eligible: Fixed mask [N] of industries for which the concept is defined.
        apply_active_rule: Whether the activation-rate rule applies.
        cfg: The ``selection`` configuration block.

    Returns:
        A record with the chosen index, sign, validation score, coverage, and
        candidate counts. ``feature`` is None when nothing qualifies.
    """
    ok, rate = candidate_eligibility(features, proxy, eligible, apply_active_rule, cfg)
    record: dict[str, Any] = {"feature": None, "sign": None, "val_score": None, "coverage": None,
                              "active_rate": None, "act_q95_pos": None,
                              "n_coordinates": int(features.shape[-1]),
                              "n_eligible_coordinates": int(ok.sum()),
                              "n_eligible_industries": int(eligible.sum())}
    if not ok.any() or not eligible.any():
        return record
    idx = np.flatnonzero(ok)
    score, coverage = association(np.moveaxis(features[:, :, idx], -1, 0), proxy, eligible,
                                  cfg["min_obs"])
    usable = coverage >= cfg["min_industry_frac"]
    record["n_eligible_coordinates"] = int(usable.sum())
    if not usable.any():
        return record
    masked = np.where(usable, np.abs(score), -np.inf)
    best = int(np.argmax(masked))  # first maximum, hence the lower index on ties
    j = int(idx[best])
    if score[best] == 0:
        return record
    positive = features[:, :, j][features[:, :, j] > 0]
    record.update({
        "feature": j, "sign": int(np.sign(score[best])), "val_score": float(score[best]),
        "coverage": float(coverage[best]), "active_rate": float(rate[j]),
        "act_q95_pos": float(np.percentile(positive, 95)) if positive.size else None,
    })
    return record


def matched_control_features(z_val: np.ndarray, target: int, exclude: set[int], n_controls: int,
                             cfg: dict[str, Any]) -> list[int]:
    """Choose matched random dictionary features on validation data.

    Controls are the eligible features nearest to the target in standardised
    log activation frequency and log mean positive magnitude, excluding every
    selected primary concept feature. Ties go to the lower index.

    Args:
        z_val: Validation latents, shape [T, N, m].
        target: Index of the selected feature.
        exclude: Indices that may not serve as controls.
        n_controls: Maximum number of controls.
        cfg: The ``selection`` configuration block.

    Returns:
        Control feature indices, nearest first.
    """
    flat = z_val.reshape(-1, z_val.shape[-1])
    active = flat > 0
    freq = active.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = np.where(active, flat, 0.0).sum(axis=0) / np.maximum(active.sum(axis=0), 1)
    ok = (freq >= cfg["min_active"]) & (freq <= cfg["max_active"]) & (mag > 0)
    ok[target] = True
    stats = np.stack([np.log(np.maximum(freq, 1e-12)), np.log(np.maximum(mag, 1e-12))], axis=1)
    pool = np.flatnonzero(ok)
    centre, spread = stats[pool].mean(axis=0), stats[pool].std(axis=0)
    spread[spread == 0] = 1.0
    standard = (stats - centre) / spread
    dist = np.sqrt(((standard - standard[target]) ** 2).sum(axis=1))
    candidates = [int(j) for j in pool if j != target and j not in exclude]
    candidates.sort(key=lambda j: (dist[j], j))
    return candidates[:n_controls]


def random_unit_directions(n: int, d: int, key: list[int]) -> np.ndarray:
    """Fixed random unit directions, shape [n, d], from a deterministic key."""
    rng = np.random.default_rng(key)
    v = rng.standard_normal((n, d))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def choose_h1_site(val_metrics: dict[str, dict[str, float]], contextual_sites: list[str],
                   r2_min: float, degradation_max: float, fallback: str) -> tuple[str, bool]:
    """Fix the confirmatory H1 site from validation metrics only.

    Args:
        val_metrics: Site to {"r2", "rel_rmse_degradation"} on validation.
        contextual_sites: Sites that follow at least one attention layer.
        r2_min: Reconstruction R^2 threshold.
        degradation_max: Maximum relative RMSE degradation.
        fallback: Site used when none qualifies.

    Returns:
        A tuple of (site name, whether it qualified on validation).
    """
    qualifying = [s for s in contextual_sites
                  if val_metrics[s]["r2"] >= r2_min
                  and val_metrics[s]["rel_rmse_degradation"] <= degradation_max]
    if not qualifying:
        return fallback, False
    best = max(qualifying, key=lambda s: (val_metrics[s]["r2"], -contextual_sites.index(s)))
    return best, True


def frozen_sign(record: dict[str, Any]) -> Optional[int]:
    """Return the frozen orientation of a manifest record, or None if missing."""
    return None if record.get("feature") is None else int(record["sign"])
