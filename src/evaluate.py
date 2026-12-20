"""Evaluation routines for the three research questions.

RQ1: reconstruction, sparsity, and forecast fidelity under replacement.
RQ2: held-out association of frozen candidates with concept proxies.
RQ3: residual-preserving interventions with matched controls.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from src import interventions as iv
from src.data import Prepared
from src.models.itransformer import _Forecaster
from src.models.representation_baselines import PCA, reconstruction_r2
from src.select_features import concept_industry_mask
from src.statistics import (association, bootstrap_statistic, bootstrap_summary, holm,
                            partial_association)
from src.store import Store
from src.train_forecaster import predict
from src.train_sae import encode_np, latent_stats, load_sae, reconstruct_np


def load_pca(store: Store, kind: str, seed: int, site: str) -> PCA:
    """Load the PCA fitted on training activations of a site."""
    z = np.load(store.pca_path(kind, seed, site))
    return PCA(mean=z["mean"], components=z["components"], explained=z["explained"])


def rep_features(store: Store, kind: str, seed: int, site: str, method: str, split: str,
                 k: int, device: torch.device) -> np.ndarray:
    """Return features [T, N, p] of one representation method on a split.

    Args:
        store: Artifact store (test access is guarded by the store).
        kind: Forecaster kind.
        seed: Forecaster seed.
        site: Site name.
        method: "sae", "dense_ae", "raw", or "pca".
        split: Data split.
        k: Top-K value for the sparse autoencoder.
        device: Torch device.
    """
    h = store.load_act(kind, seed, site, split)
    if method == "raw":
        return h
    if method == "pca":
        return load_pca(store, kind, seed, site).transform(h).astype(np.float32)
    tag = f"k{k}" if method == "sae" else "dense"
    return encode_np(load_sae(str(store.sae_path(kind, seed, site, tag))), h, device)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def representation_rows(store: Store, prep: Prepared, model: _Forecaster, kind: str, seed: int,
                        site: str, split: str, tags: list[str], pca_q: list[int], scale: float,
                        device: torch.device) -> list[dict[str, Any]]:
    """RQ1 metrics for every representation at one site and split.

    Replaces the whole activation tensor at the site with its reconstruction
    and records the forecast degradation.

    Args:
        store: Artifact store.
        prep: Prepared dataset.
        model: Frozen forecaster.
        kind: Forecaster kind.
        seed: Forecaster seed.
        site: Site name.
        split: Data split (test is guarded by the store).
        tags: Autoencoder tags to evaluate, for example ["k8", "dense"].
        pca_q: PCA component counts to evaluate.
        scale: Target scale used in training.
        device: Torch device.

    Returns:
        One row per representation with reconstruction and replacement metrics.
    """
    idx = store.origins(prep, split)
    h = store.load_act(kind, seed, site, split)
    y = prep.targets[idx]
    clean = predict(model, prep, idx, device, scale)
    clean_rmse = _rmse(clean, y)
    pca = load_pca(store, kind, seed, site)
    base = {"model": kind, "seed": seed, "site": site, "split": split, "clean_rmse": clean_rmse,
            "n_origins": len(idx)}
    rows = []

    def finish(row: dict[str, Any], h_hat: np.ndarray, replacement) -> None:
        pred = predict(model, prep, idx, device, scale, site_fn=iv.replace_site(site, replacement))
        row.update({
            "recon_mse": float(np.mean((h - h_hat) ** 2)),
            "recon_r2_vs_train_mean": reconstruction_r2(h, h_hat, pca.mean),
            "replacement_rmse": _rmse(pred, y),
            "rel_rmse_degradation": (_rmse(pred, y) - clean_rmse) / clean_rmse,
            "rmse_vs_clean_prediction": _rmse(pred, clean),
        })
        rows.append({**base, **row})

    for tag in tags:
        sae = load_sae(str(store.sae_path(kind, seed, site, tag))).to(device)
        stats = latent_stats(encode_np(sae, h, device))
        finish({"method": "dense_ae" if tag == "dense" else "sae", "k": sae.k,
                "n_features": sae.n_latents, "mean_l0": stats["mean_l0"],
                "dead_ratio": stats["dead_ratio"]},
               reconstruct_np(sae, h, device), lambda t, s=sae: s(t)[0])
    for q in pca_q:
        comp = torch.from_numpy(pca.components[:q]).to(device)
        mean = torch.from_numpy(pca.mean).to(device)
        finish({"method": "pca", "k": None, "n_features": q, "mean_l0": float(q), "dead_ratio": 0.0},
               pca.reconstruct(h, q), lambda t, c=comp, m=mean: (t - m) @ c.T @ c + m)
    return rows


def run_test(stat, n: int, stat_cfg: dict[str, Any], block: Optional[int] = None) -> dict[str, Any]:
    """Bootstrap a statistic over ordered origins; a missing statistic is not evaluable.

    Args:
        stat: Function mapping index arrays [b, n] to statistics [b], or None.
        n: Number of ordered origins.
        stat_cfg: The ``statistics`` configuration block.
        block: Optional block length override (sensitivity analyses).

    Returns:
        Estimate, marginal percentile interval, raw one-sided p-value against
        zero, and the fraction of invalid resamples. A missing test has p = 1.
    """
    if stat is None:
        return missing_result()
    obs, boot = bootstrap_statistic(stat, n, block or stat_cfg["block_length"],
                                    stat_cfg["n_boot"], stat_cfg["seed"])
    return bootstrap_summary(obs, boot)


def missing_result() -> dict[str, Any]:
    """Result record of a test that could not be evaluated (enters Holm with p = 1)."""
    return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_raw": 1.0,
            "n_boot_valid": 0, "invalid_resample_frac": np.nan}


def assoc_stat(feature: np.ndarray, proxy: np.ndarray, eligible: np.ndarray, sign: int,
               min_obs: int):
    """Statistic: oriented within-industry Spearman association of a frozen candidate.

    Args:
        feature: Candidate activations on the evaluation split, shape [T, N].
        proxy: Concept proxy on the same origins, shape [T, N].
        eligible: Fixed eligible-industry mask [N].
        sign: Orientation frozen on validation.
        min_obs: Minimum observations per industry.
    """
    def stat(idx: np.ndarray) -> np.ndarray:
        return sign * association(feature[idx], proxy[idx], eligible, min_obs)[0]
    return stat


def paired_assoc_stat(f_a: np.ndarray, sign_a: int, f_b: np.ndarray, sign_b: int,
                      proxy: np.ndarray, eligible: np.ndarray, min_obs: int):
    """Statistic: oriented association of a minus that of b on shared resamples."""
    stat_a = assoc_stat(f_a, proxy, eligible, sign_a, min_obs)
    stat_b = assoc_stat(f_b, proxy, eligible, sign_b, min_obs)
    return lambda idx: stat_a(idx) - stat_b(idx)


def concept_test(feature: np.ndarray, proxy: np.ndarray, eligible: np.ndarray, sign: int,
                 stat_cfg: dict[str, Any], min_obs: int, block: Optional[int] = None) -> dict[str, Any]:
    """Held-out oriented association of one frozen candidate, with coverage."""
    out = run_test(assoc_stat(feature, proxy, eligible, sign, min_obs), feature.shape[0],
                   stat_cfg, block)
    out["coverage"] = float(association(feature, proxy, eligible, min_obs)[1])
    return out


def paired_concept_test(f_a: np.ndarray, sign_a: int, f_b: np.ndarray, sign_b: int,
                        proxy: np.ndarray, eligible: np.ndarray, stat_cfg: dict[str, Any],
                        min_obs: int) -> dict[str, Any]:
    """Paired difference of oriented associations (a minus b) on shared resamples."""
    return run_test(paired_assoc_stat(f_a, sign_a, f_b, sign_b, proxy, eligible, min_obs),
                    proxy.shape[0], stat_cfg)


def _per_date(values: np.ndarray, rows: np.ndarray, n_dates: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum example values by origin date; returns (sums [T], counts [T])."""
    ok = np.isfinite(values)
    sums = np.bincount(rows[ok], weights=values[ok], minlength=n_dates)
    counts = np.bincount(rows[ok], minlength=n_dates)
    return sums, counts


def ratio_bootstrap(sums: np.ndarray, counts: np.ndarray, stat_cfg: dict[str, Any]) -> dict[str, Any]:
    """Bootstrap the example mean sum/count by resampling whole dates."""
    def stat(idx: np.ndarray) -> np.ndarray:
        den = counts[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, sums[idx].sum(axis=1) / den, np.nan)

    if counts.sum() == 0:
        return missing_result()
    return run_test(stat, len(sums), stat_cfg)


def run_concept_interventions(
    model: _Forecaster, prep: Prepared, idx: np.ndarray, z_j: np.ndarray, proxy: np.ndarray,
    eligible: np.ndarray, direction: np.ndarray, random_dirs: np.ndarray,
    matched: list[tuple[np.ndarray, np.ndarray]], cfg: dict[str, Any], scale: float,
    device: torch.device,
) -> Optional[dict[str, Any]]:
    """Run targeted and control interventions for one concept feature.

    Args:
        model: Frozen forecaster.
        prep: Prepared dataset.
        idx: Forecast-origin indices of the evaluation split.
        z_j: Activations of the selected feature on the split, shape [T, N].
        proxy: Concept proxy on the split, shape [T, N].
        eligible: Fixed eligible-industry mask [N].
        direction: Decoder direction of the selected feature, shape [d].
        random_dirs: Fixed random unit directions, shape [R, d].
        matched: List of (decoder direction [d], activations [T, N]) for the
            matched control features.
        cfg: The ``interventions`` configuration block.
        scale: Target scale used in training.
        device: Torch device.

    Returns:
        Raw deltas and example metadata, or None if no example is active.
        Deltas have shape [E, D, A, N] with direction order: targeted, the
        random directions, then the matched features. Every control uses the
        same scalar alpha * z_j, so perturbation norms are matched.
    """
    rows_ok = np.isfinite(proxy) & eligible[None, :]
    rows, src = iv.sample_examples(z_j, rows_ok, cfg["max_examples"], cfg["sample_seed"])
    if rows.size == 0:
        return None
    n_active = int(((z_j > 0) & rows_ok).sum())
    dirs = np.concatenate([direction[None, :], random_dirs]
                          + [m[0][None, :] for m in matched]).astype(np.float32)
    clean, deltas = iv.intervention_deltas(model, prep.windows(idx[rows]), src, z_j[rows, src],
                                           dirs, cfg["alphas"], cfg["site"], scale, device)
    matched_active = (np.stack([m[1][rows, src] > 0 for m in matched], axis=1)
                      if matched else np.zeros((rows.size, 0), dtype=bool))
    return {"rows": rows, "src": src, "coef": z_j[rows, src], "clean": clean, "deltas": deltas,
            "n_random": random_dirs.shape[0], "matched_active": matched_active,
            "targets": prep.targets[idx[rows]],
            "activation_coverage": n_active / max(int(rows_ok.sum()), 1),
            "sampling_coverage": rows.size / max(n_active, 1)}


def summarize_interventions(res: dict[str, Any], alphas: list[float]) -> list[dict[str, Any]]:
    """Summarise targeted and control effects per alpha for one concept."""
    m = iv.effect_measures(res["deltas"], res["src"])  # each [E, D, A]
    clean_self = res["clean"][np.arange(len(res["src"])), res["src"]]
    m["self_abs_relative_to_clean"] = m["self_abs"] / clean_self[:, None, None]
    n_r = res["n_random"]
    out = []
    err_clean = np.mean((res["clean"] - res["targets"]) ** 2, axis=-1)  # [E]
    mse_change = np.mean((res["clean"][:, None, None, :] + res["deltas"]
                          - res["targets"][:, None, None, :]) ** 2, axis=-1) - err_clean[:, None, None]
    for a, alpha in enumerate(alphas):
        groups = {"targeted": (slice(0, 1), None), "random_direction": (slice(1, 1 + n_r), None)}
        if res["matched_active"].shape[1]:
            groups["matched_feature"] = (slice(1 + n_r, None), res["matched_active"])
        for name, (sl, mask) in groups.items():
            row = {"alpha": alpha, "control": name}
            if mask is None:
                row["n_examples"] = int(res["rows"].size)
                for key, arr in m.items():
                    row[key] = float(arr[:, sl, a].mean())
                row["mse_change_vs_clean"] = float(mse_change[:, sl, a].mean())
            else:
                weight = mask.astype(float)
                row["n_examples"] = int(mask.any(axis=1).sum())
                row["coverage"] = float(mask.any(axis=1).mean())
                for key, arr in m.items():
                    row[key] = (float((arr[:, sl, a] * weight).sum() / weight.sum())
                                if weight.sum() else np.nan)
                row["mse_change_vs_clean"] = (float((mse_change[:, sl, a] * weight).sum() / weight.sum())
                                              if weight.sum() else np.nan)
            out.append(row)
    return out


def ablation_contrast(res: dict[str, Any], alphas: list[float]) -> np.ndarray:
    """Per-example targeted minus mean random-direction all-target effect at alpha = -1."""
    a = alphas.index(-1.0)
    all_abs = iv.effect_measures(res["deltas"], res["src"])["all_abs"][:, :, a]
    return all_abs[:, 0] - all_abs[:, 1:1 + res["n_random"]].mean(axis=1)


def h3a_arrays(contrasts: dict[str, Optional[tuple[np.ndarray, np.ndarray]]],
               n_dates: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-concept, per-date sums and counts of the ablation contrast, shape [C, T]."""
    sums, counts = np.zeros((len(contrasts), n_dates)), np.zeros((len(contrasts), n_dates))
    for c, item in enumerate(contrasts.values()):
        if item is not None:
            sums[c], counts[c] = _per_date(item[0], item[1], n_dates)
    return sums, counts


def h3a_stat(sums: np.ndarray, counts: np.ndarray):
    """Primary H3a statistic: equal-weight mean over concepts of the conditional contrast.

    For each concept the contrast is the mean over its active examples of
    (targeted all-target effect minus mean random-direction effect) at
    alpha = -1, recomputed as sum / count inside every resample. A concept
    with no candidate or no example contributes zero. If a resample contains
    no example of an otherwise available concept, that concept contributes
    zero in that resample (empty-denominator rule, fixed in advance).
    """
    def stat(idx: np.ndarray) -> np.ndarray:
        num, den = sums[:, idx].sum(axis=-1), counts[:, idx].sum(axis=-1)  # [C, b]
        return np.where(den > 0, num / np.maximum(den, 1), 0.0).mean(axis=0)
    return stat


def h3a_date_level_stat(sums: np.ndarray, counts: np.ndarray):
    """Secondary H3a statistic: date-level means, zero-filled where a concept is inactive."""
    series = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0).mean(axis=0)
    return lambda idx: series[idx].mean(axis=1)


def h3a_empty_denominator_frac(counts: np.ndarray, stat_cfg: dict[str, Any]) -> float:
    """Share of (available concept, resample) pairs with no example in the resample."""
    from src.statistics import block_bootstrap_indices
    available = counts.sum(axis=1) > 0
    if not available.any():
        return float("nan")
    idx = block_bootstrap_indices(counts.shape[1], stat_cfg["block_length"], stat_cfg["n_boot"],
                                  stat_cfg["seed"])
    return float((counts[available][:, idx].sum(axis=-1) == 0).mean())


def h3b_stat(res: Optional[dict[str, Any]], sign: Optional[int], alphas: list[float], n_dates: int):
    """H3b statistic: mean of s * (yhat_self(alpha=+1) - yhat_self(alpha=-1)) for T1.

    Returns:
        A tuple of (statistic or None, share of examples in the expected direction).
    """
    if res is None or sign is None:
        return None, float("nan")
    signed = iv.effect_measures(res["deltas"], res["src"])["self_signed"][:, 0, :]
    response = sign * (signed[:, alphas.index(1.0)] - signed[:, alphas.index(-1.0)])
    sums, counts = _per_date(response, res["rows"], n_dates)

    def stat(idx: np.ndarray) -> np.ndarray:
        den = counts[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, sums[idx].sum(axis=1) / den, np.nan)
    return stat, float((response > 0).mean())


SUPPORTED = "supported"
WEAK = "statistically detectable but practically weak"
INCONCLUSIVE = "inconclusive"
UNSUPPORTED = "unsupported"
NOT_EVALUABLE = "not evaluable"


def decide(estimate: float, p_raw: float, p_holm: float, threshold: float, alpha_level: float) -> str:
    """Exhaustive decision rule for one confirmatory test.

    The significance test is always against zero; ``threshold`` is a separate
    practical-relevance criterion on the point estimate (zero for tests that
    have none).

    1. not evaluable: the estimate is missing (the test enters Holm with p = 1).
    2. supported: estimate > 0, Holm p < alpha, and estimate >= threshold.
    3. statistically detectable but practically weak: estimate > 0, Holm p <
       alpha, and estimate < threshold.
    4. inconclusive: estimate > 0, Holm p >= alpha, and either raw p < alpha or
       (threshold > 0 and estimate >= threshold).
    5. unsupported: everything else.
    """
    if estimate is None or not np.isfinite(estimate):
        return NOT_EVALUABLE
    if estimate > 0 and p_holm < alpha_level:
        return SUPPORTED if estimate >= threshold else WEAK
    if estimate > 0 and (p_raw < alpha_level or (threshold > 0 and estimate >= threshold)):
        return INCONCLUSIVE
    return UNSUPPORTED


def hypothesis_table(tests: list[dict[str, Any]], alpha_level: float) -> list[dict[str, Any]]:
    """Apply Holm correction over the fixed confirmatory family and decide.

    Args:
        tests: One record per confirmatory subtest with keys ``hypothesis``,
            ``subtest``, ``estimate``, ``ci_low``, ``ci_high``, ``p_raw``, and
            ``threshold``. Missing tests carry p_raw = 1.
        alpha_level: Family-wise significance level.

    Returns:
        The records with Holm-adjusted p-values and decisions. Intervals are
        marginal, not simultaneous.
    """
    adjusted = holm([t["p_raw"] for t in tests])
    out = []
    for test, p_adj in zip(tests, adjusted):
        out.append({**test, "p_holm": p_adj, "family_size": len(tests),
                    "decision": decide(test["estimate"], test["p_raw"], p_adj, test["threshold"],
                                       alpha_level)})
    return out


def summarize_hypotheses(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine subtest decisions into one label per hypothesis.

    All subtests share a label: that label. Otherwise: partially supported if
    at least one subtest is supported; unsupported if every subtest is
    unsupported or not evaluable; inconclusive in all remaining cases.
    """
    out = []
    for name in dict.fromkeys(r["hypothesis"] for r in rows):
        labels = [r["decision"] for r in rows if r["hypothesis"] == name]
        if len(set(labels)) == 1:
            overall = labels[0]
        elif SUPPORTED in labels:
            overall = "partially supported"
        elif set(labels) <= {UNSUPPORTED, NOT_EVALUABLE}:
            overall = UNSUPPORTED
        else:
            overall = INCONCLUSIVE
        out.append({"hypothesis": name, "n_subtests": len(labels), "overall": overall,
                    "subtest_decisions": "; ".join(labels)})
    return out


def eligible_mask(concept: str, group_ids: np.ndarray) -> np.ndarray:
    """Alias of :func:`concept_industry_mask` for evaluation code."""
    return concept_industry_mask(concept, group_ids)
