"""Secondary diagnostics and descriptive estimands of amendment B4.

Nothing here selects features, fits readouts, or changes a confirmatory
test. The diagnostics stage reads training and validation rows only; the
functions that take a ``split`` argument are called on the test split solely
by the locked evaluation (``analysis.stage_test``) on an unlocked context.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import evaluate as ev
from src import interventions as iv
from src.models.representation_baselines import reconstruction_r2
from src.study2 import concepts as c2
from src.study2 import readouts as ro
from src.study2.pipeline import (TRAINED_KINDS, Ctx, _mark, _require, centred_ckpt, centred_forecast,
                                 linear_baselines)
from src.train_forecaster import predict
from src.train_sae import encode_np, load_sae, reconstruct_np

Cell = tuple[str, int, str, str]

# Descriptive secondary estimands (amendment B4). Conditional score = registered
# within-industry partial Spearman association; all at the cross-variable primary
# site, confirmatory readout size, for C1 and C2.
ESTIMANDS: dict[str, str] = {
    "S1": "sparse autoencoder readout (confirmatory size): full model minus the same model with "
          "attention masked at inference (same autoencoder, same readout)",
    "S2": "whole-code readout: full model minus twin (each with its own autoencoder)",
    "S3": "full-activation readout: full model minus twin",
    "S4": "whole-representation readout, full model: activation minus autoencoder reconstruction",
    "S5": "confirmatory-size readout, full model: sparse autoencoder minus principal components",
    "S6": "mean over all model seeds of the H2b contrast (full minus twin, confirmatory size)",
    "S7": "change in forecast mean squared error under ablation (alpha = -1): targeted direction, "
          "random directions, and their difference, per concept",
    "S8": "H3a ablation contrast with each distinct feature weighted equally (concepts sharing a "
          "feature are averaged first)",
}


# --------------------------------------------------------------------------- pure helpers


def centring_decomposition(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Raw and post-centred mean squared error of forecasts of a zero-sum target.

    For complete, equally weighted cross-sections whose targets sum to zero on
    every date, MSE(pred) = MSE(pred centred) + mean_t(mean_i(pred)^2).

    Args:
        y: Targets, shape [T, N], finite.
        pred: Forecasts, shape [T, N], finite.

    Returns:
        ``raw_mse``, ``centred_mse``, ``mean_violation``, the identity residual,
        and the largest absolute cross-sectional mean of the target.
    """
    if y.shape != pred.shape or not (np.isfinite(y).all() and np.isfinite(pred).all()):
        raise ValueError("Targets and forecasts must be finite and aligned.")
    mu = pred.mean(axis=1, keepdims=True)
    raw = float(((pred - y) ** 2).mean())
    centred = float(((pred - mu - y) ** 2).mean())
    violation = float((mu ** 2).mean())
    return {"raw_mse": raw, "centred_mse": centred, "mean_violation": violation,
            "identity_residual": raw - centred - violation,
            "target_mean_abs_max": float(np.abs(y.mean(axis=1)).max())}


def shock_concentration_oracle(returns: np.ndarray, rows: np.ndarray, window: int) -> np.ndarray:
    """T3 recomputed by an explicit loop: max(r^2) / sum(r^2) over the trailing window.

    Args:
        returns: Raw returns, shape [T, N].
        rows: Row indices (forecast origins) at which to compute the value.
        window: Trailing window length; the window ends at the origin row, inclusive.

    Returns:
        Array [len(rows), N]; NaN where the window is incomplete, contains a
        missing value, or has zero total.
    """
    out = np.full((len(rows), returns.shape[1]), np.nan)
    for a, t in enumerate(rows):
        if t - window + 1 < 0:
            continue
        sq = returns[t - window + 1:t + 1] ** 2  # [window, N]
        total = sq.sum(axis=0)
        ok = np.isfinite(total) & (total > 0)
        out[a, ok] = sq[:, ok].max(axis=0) / total[ok]
    return out


def unique_feature_stat(sums: np.ndarray, counts: np.ndarray, feature_ids: list[Optional[int]]
                        ) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """S8: ablation contrast averaged within each distinct feature, then over features.

    Args:
        sums: Per-concept, per-date sums of the ablation contrast, shape [C, T].
        counts: Matching example counts, shape [C, T].
        feature_ids: Intervention feature of each concept (None if it has none).

    Returns:
        A bootstrap statistic over date index arrays, or None without features.
        Concepts with no feature are omitted. A concept with no example in a
        resample contributes zero (the registered empty-denominator rule).
    """
    groups: dict[int, list[int]] = {}
    for c, j in enumerate(feature_ids):
        if j is not None:
            groups.setdefault(int(j), []).append(c)
    if not groups:
        return None

    def stat(idx: np.ndarray) -> np.ndarray:
        num, den = sums[:, idx].sum(axis=-1), counts[:, idx].sum(axis=-1)  # [C, b]
        per_concept = np.where(den > 0, num / np.maximum(den, 1), 0.0)
        return np.mean([per_concept[members].mean(axis=0) for members in groups.values()], axis=0)
    return stat


def _interval(stat, n: int, scfg: dict[str, Any]) -> dict[str, Any]:
    """Estimate and two-sided 95% percentile interval; no p-value (descriptive)."""
    res = ev.run_test(stat, n, scfg)
    return {"estimate": res["estimate"], "ci_low": res["ci_low"], "ci_high": res["ci_high"],
            "n_boot_valid": res["n_boot_valid"], "invalid_resample_frac": res["invalid_resample_frac"]}


# --------------------------------------------------------------------------- forecasts


def postcentred_rows(ctx: Ctx, split: str) -> list[dict[str, Any]]:
    """Raw and post-centred forecast error of every frozen forecaster on one split."""
    prep, idx = ctx.prep, ctx.origins(split)
    y = prep.targets[idx]
    preds: list[tuple[str, Any, str, np.ndarray]] = []
    for kind in TRAINED_KINDS + ["masked"]:
        for seed in (ctx.cfg["seeds"] if kind != "masked" else [ctx.primary]):
            preds.append((kind, seed, "relative",
                          predict(ctx.model(kind, seed), prep, idx, ctx.device, ctx.scale)))
    for name, values in linear_baselines(ctx).items():
        preds.append((name, None, "relative", values[idx]))
    for seed in ctx.cfg["seeds"]:
        if centred_ckpt(ctx, seed).exists():
            preds.append(("independent_centred", seed, "absolute", centred_forecast(ctx, seed, idx)))
    rows = [{"model": m, "seed": s, "split": split, "training_target": t, "n_origins": len(idx),
             **centring_decomposition(y, p)} for m, s, t, p in preds]
    by = {(r["model"], r["seed"]): r for r in rows}
    loss = {(m, s): p for m, s, _, p in preds}
    for seed in ctx.cfg["seeds"]:
        twin, full = by[("twin", seed)], by[("itransformer", seed)]
        gain = twin["raw_mse"] - full["raw_mse"]
        row = {"model": "contrast_twin_minus_itransformer", "seed": seed, "split": split,
               "n_origins": len(idx), "raw_gap": gain,
               "centred_gap": twin["centred_mse"] - full["centred_mse"],
               "mechanical_recovery": ((twin["raw_mse"] - twin["centred_mse"]) / gain
                                       if gain > 1e-12 else np.nan)}
        if seed == ctx.primary:  # paired interval over dates for the centred gap
            pt, pf = loss[("twin", seed)], loss[("itransformer", seed)]
            d = (((pt - pt.mean(axis=1, keepdims=True) - y) ** 2).mean(axis=1)
                 - ((pf - pf.mean(axis=1, keepdims=True) - y) ** 2).mean(axis=1))
            res = _interval(lambda i, d=d: d[i].mean(axis=1), len(idx), ctx.cfg["statistics"])
            row.update({"centred_gap_ci_low": res["ci_low"], "centred_gap_ci_high": res["ci_high"]})
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- proxy oracle


def t3_oracle_rows(ctx: Ctx) -> list[dict[str, Any]]:
    """Compare the stored T3 proxy with two independent recomputations (train and validation).

    The first recomputation uses raw returns; the second uses the last
    ``window`` steps of the model's own input window after undoing the input
    scaling, which shows that the proxy is a function of the model input.
    """
    prep, w, eps = ctx.prep, ctx.cfg["concepts"]["window"], ctx.cfg["concepts"]["ratio_eps"]
    rows = []
    for split in ("train", "val"):
        idx = ctx.origins(split)
        stored = ctx.proxies["T3"][idx]
        from_returns = shock_concentration_oracle(prep.returns, idx, w)
        x = prep.windows(idx).numpy().astype(np.float64)[:, -w:, :]  # [T, w, N]
        sq = (x * (prep.std + 1e-8) + prep.mean) ** 2
        from_input = sq.max(axis=1) / sq.sum(axis=1)
        for name, oracle in (("raw_returns", from_returns), ("model_input_window", from_input)):
            ok = np.isfinite(stored) & np.isfinite(oracle)
            rho = [spearmanr(stored[ok[:, i], i], oracle[ok[:, i], i])[0]
                   for i in range(stored.shape[1]) if ok[:, i].sum() > 2]
            err = float(np.abs(stored[ok] - oracle[ok]).max()) if ok.any() else np.nan
            tol = 1e-6  # the stored proxy uses cumulative sums; input windows are float32
            rows.append({"split": split, "oracle": name, "n_compared": int(ok.sum()),
                         "n_stored_only": int((np.isfinite(stored) & ~np.isfinite(oracle)).sum()),
                         "n_oracle_only": int((~np.isfinite(stored) & np.isfinite(oracle)).sum()),
                         "max_abs_error": err, "min_within_industry_spearman": float(np.min(rho)),
                         "ratio_eps_in_stored_proxy": eps, "tolerance": tol,
                         "passed": bool(err <= tol and np.min(rho) > 0.999)})
    return rows


# --------------------------------------------------------------------------- masking


def masking_rows(ctx: Ctx, fits: dict[tuple[Cell, str], dict[str, Any]], split: str
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Full model against the same model with attention masked at inference, one split.

    The autoencoder, the selected features, and every readout are those of the
    full model, frozen. Reconstruction error is reported both relative to each
    condition's own variance about the full model's training mean and
    relative to the full condition's variance (a common reference scale).

    Returns:
        Condition-level rows and feature-level rows.
    """
    site, primary, rcfg = ctx.cfg["primary_sites"]["cross"], ctx.primary, ctx.cfg["readouts"]
    idx, k_conf = ctx.origins(split), rcfg["k_confirmatory"]
    sae = load_sae(str(ctx.store.sae_path("itransformer", primary, site, f"k{ctx.k_star}")))
    train_mean = ctx.store.load_act("itransformer", primary, site, "train")
    train_mean = train_mean.reshape(-1, train_mean.shape[-1]).mean(axis=0)
    h_full = ctx.store.load_act("itransformer", primary, site, split)
    common = float(((h_full - train_mean) ** 2).sum())
    y = ctx.prep.targets[idx]
    sae_cell: Cell = ("itransformer", primary, site, "sae")
    raw_cell: Cell = ("itransformer", primary, site, "raw")
    selected: dict[int, list[str]] = {}
    for concept in c2.CROSS_VARIABLE:
        fit = fits.get((sae_cell, concept))
        if fit is None:
            continue
        for j in (fit.get("greedy") or list(fit["order"]))[:k_conf]:
            selected.setdefault(int(j), []).append(f"{concept} readout")
        if fit["top1"] is not None:
            selected.setdefault(int(fit["top1"]), []).append(f"{concept} intervention")
    cond_rows, feat_rows = [], []
    for kind in ("itransformer", "masked"):
        h = ctx.store.load_act(kind, primary, site, split)
        z = encode_np(sae, h, ctx.device)
        h_hat = reconstruct_np(sae, h, ctx.device)
        norm = np.linalg.norm(h.reshape(-1, h.shape[-1]), axis=1)
        pred = predict(ctx.model(kind, primary), ctx.prep, idx, ctx.device, ctx.scale)
        row = {"condition": "full" if kind == "itransformer" else "masked", "split": split, "site": site,
               "forecast_mse": float(((pred - y) ** 2).mean()),
               "recon_r2_own_condition": reconstruction_r2(h, h_hat, train_mean),
               "recon_error_over_full_variance": float(((h - h_hat) ** 2).sum()) / common,
               "variance_over_full_variance": float(((h - train_mean) ** 2).sum()) / common,
               "shift_from_full_over_full_variance": float(((h - h_full) ** 2).sum()) / common,
               "mean_l0": float((z > 0).sum(axis=-1).mean()),
               **{f"l2_norm_q{q:02d}": float(np.quantile(norm, q / 100)) for q in (5, 25, 50, 75, 95)}}
        for concept in c2.CROSS_VARIABLE:
            proxy, elig = ctx.proxies[concept][idx], c2.eligible_mask(concept, ctx.group_ids)
            controls = [ctx.proxies[name][idx] for name in c2.OWN_HISTORY]
            for label, cell, feats, k in ((f"sae_k{k_conf}", sae_cell, z, k_conf),
                                          ("sae_whole", sae_cell, z, "all"), ("activation_whole", raw_cell, h, "all")):
                fit = fits.get((cell, concept))
                if fit is not None and k in fit["fits"]:
                    row[f"{concept}_{label}"] = ro.score(ro.readout_values(feats, fit["fits"][k]), proxy,
                                                         elig, rcfg["min_obs"], controls)
        cond_rows.append(row)
        for j, roles in selected.items():
            col = z[:, :, j].reshape(-1)
            pos = col[col > 0]
            feat_rows.append({"condition": row["condition"], "split": split, "site": site, "feature": j,
                              "roles": "; ".join(roles), "nonzero_rate": float((col > 0).mean()),
                              "mean_activation": float(col.mean()),
                              "median_when_active": float(np.median(pos)) if pos.size else np.nan,
                              "q90_when_active": float(np.quantile(pos, 0.9)) if pos.size else np.nan})
    return cond_rows, feat_rows


# --------------------------------------------------------------------------- seeds


def seed_variability_rows(scores: pd.DataFrame, cfg: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Per-seed full, twin, and full-minus-twin conditional scores with descriptive summaries."""
    site, k_conf = cfg["primary_sites"]["cross"], cfg["readouts"]["k_confirmatory"]
    frame = scores[(scores.split == split) & (scores.site == site) & (scores.method == "sae")]
    rows = []
    for concept in c2.CROSS_VARIABLE:
        for k in (str(k_conf), "all"):
            sub = frame[(frame.concept == concept) & (frame.k.astype(str) == k)]
            diffs = []
            for seed in cfg["seeds"]:
                val = {kind: sub[(sub.model == kind) & (sub.seed == seed)].conditional_score
                       for kind in TRAINED_KINDS}
                if any(v.empty for v in val.values()):
                    rows.append({"concept": concept, "k": k, "split": split, "seed": seed, "note": "missing"})
                    continue
                full, twin = float(val["itransformer"].iloc[0]), float(val["twin"].iloc[0])
                diffs.append(full - twin)
                rows.append({"concept": concept, "k": k, "split": split, "seed": seed, "full": full,
                             "twin": twin, "full_minus_twin": full - twin})
            if diffs:
                rows.append({"concept": concept, "k": k, "split": split, "seed": "summary",
                             "full_minus_twin": float(np.mean(diffs)), "median": float(np.median(diffs)),
                             "sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan,
                             "min": float(np.min(diffs)), "max": float(np.max(diffs)), "n_seeds": len(diffs)})
    return rows


# --------------------------------------------------------------------------- contrasts S1 to S6


def contrast_rows(ctx: Ctx, fits: dict[tuple[Cell, str], dict[str, Any]], split: str,
                  feature_fn: Callable[[Ctx, Cell, str], np.ndarray]) -> list[dict[str, Any]]:
    """Descriptive contrasts S1 to S6 with paired block-bootstrap intervals on one split.

    Args:
        ctx: Run context.
        fits: Frozen training-fitted readouts.
        split: Evaluation split.
        feature_fn: ``analysis.features`` (passed in to avoid a circular import).

    Returns:
        One row per estimand and concept, with both component scores. An
        estimand whose readout is missing is reported as not available.
    """
    cfg, rcfg, scfg = ctx.cfg, ctx.cfg["readouts"], ctx.cfg["statistics"]
    site, primary, k_conf = cfg["primary_sites"]["cross"], ctx.primary, rcfg["k_confirmatory"]
    idx = ctx.origins(split)
    cache: dict[Cell, np.ndarray] = {}

    def stat(cell: Cell, concept: str, k: Any, owner: Optional[Cell] = None):
        fit = fits.get((owner or cell, concept))
        if fit is None or k not in fit["fits"]:
            return None
        if cell not in cache:
            cache[cell] = feature_fn(ctx, cell, split)
        values = ro.readout_values(cache[cell], fit["fits"][k])
        return ro.partial_stat(values, ctx.proxies[concept][idx],
                               [ctx.proxies[name][idx] for name in c2.OWN_HISTORY],
                               c2.eligible_mask(concept, ctx.group_ids), rcfg["min_obs"])

    def cell(kind: str, method: str, seed: int = primary) -> Cell:
        return (kind, seed, site, method)

    rows = []
    for concept in c2.CROSS_VARIABLE:
        pairs = {
            "S1": (stat(cell("itransformer", "sae"), concept, k_conf),
                   stat(cell("masked", "sae"), concept, k_conf, cell("itransformer", "sae"))),
            "S2": (stat(cell("itransformer", "sae"), concept, "all"), stat(cell("twin", "sae"), concept, "all")),
            "S3": (stat(cell("itransformer", "raw"), concept, "all"), stat(cell("twin", "raw"), concept, "all")),
            "S4": (stat(cell("itransformer", "raw"), concept, "all"),
                   stat(cell("itransformer", "sae_recon"), concept, "all")),
            "S5": (stat(cell("itransformer", "sae"), concept, k_conf),
                   stat(cell("itransformer", "pca"), concept, k_conf)),
        }
        for name, (a, b) in pairs.items():
            base = {"estimand": name, "concept": concept, "split": split, "site": site,
                    "definition": ESTIMANDS[name]}
            if a is None or b is None:
                rows.append({**base, "note": "not available"})
                continue
            whole = np.arange(len(idx))[None, :]
            rows.append({**base, "first": float(a(whole)[0]), "second": float(b(whole)[0]),
                         **_interval(lambda i, a=a, b=b: a(i) - b(i), len(idx), scfg)})
        per_seed = [(stat(cell("itransformer", "sae", s), concept, k_conf),
                     stat(cell("twin", "sae", s), concept, k_conf)) for s in cfg["seeds"]]
        base = {"estimand": "S6", "concept": concept, "split": split, "site": site,
                "definition": ESTIMANDS["S6"]}
        if any(a is None or b is None for a, b in per_seed):
            rows.append({**base, "note": "not available"})
        else:
            rows.append({**base, "n_seeds": len(per_seed),
                         **_interval(lambda i, p=per_seed: np.mean([a(i) - b(i) for a, b in p], axis=0),
                                     len(idx), scfg)})
    return rows


# --------------------------------------------------------------------------- interventions S7, S8


def intervention_rows(results: dict[str, Optional[dict[str, Any]]], plan: dict[str, Any],
                      sums: np.ndarray, counts: np.ndarray, alphas: list[float], n_dates: int,
                      scfg: dict[str, Any], industries: list[str]
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """S7 and S8 from the registered interventions, plus signed steering by industry.

    Args:
        results: Output of ``ev.run_concept_interventions`` per concept.
        plan: Frozen intervention plan (feature and sign per concept).
        sums: Per-concept, per-date sums of the H3a ablation contrast, [C, T].
        counts: Matching counts, [C, T].
        alphas: Intervention strengths.
        n_dates: Number of origins in the split.
        scfg: The ``statistics`` configuration block.
        industries: Industry labels.

    Returns:
        Summary rows (S7 per concept, S8) and per-industry steering rows.
    """
    a_abl, a_pos = alphas.index(-1.0), alphas.index(1.0)
    rows, by_industry = [], []

    def ratio(values: np.ndarray, where: np.ndarray):
        s, c = ev._per_date(values, where, n_dates)

        def stat(idx: np.ndarray) -> np.ndarray:
            den = c[idx].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(den > 0, s[idx].sum(axis=1) / den, np.nan)
        return stat

    for concept, res in results.items():
        if res is None:
            rows.append({"estimand": "S7", "concept": concept, "note": "no active example"})
            continue
        n_r = res["n_random"]
        err_clean = ((res["clean"] - res["targets"]) ** 2).mean(axis=-1)  # [E]
        err = ((res["clean"][:, None, :] + res["deltas"][:, :, a_abl, :]
                - res["targets"][:, None, :]) ** 2).mean(axis=-1) - err_clean[:, None]  # [E, D]
        series = {"targeted": err[:, 0], "random_direction": err[:, 1:1 + n_r].mean(axis=1)}
        series["targeted_minus_random"] = series["targeted"] - series["random_direction"]
        for name, values in series.items():
            rows.append({"estimand": "S7", "concept": concept, "feature": plan[concept]["feature"],
                         "sign": plan[concept]["sign"], "quantity": f"mse_change_{name}",
                         "n_examples": int(res["rows"].size), "clean_mse_examples": float(err_clean.mean()),
                         **_interval(ratio(values, res["rows"]), n_dates, scfg)})
        signed = iv.effect_measures(res["deltas"], res["src"])["self_signed"][:, 0, :]
        response = signed[:, a_pos] - signed[:, a_abl]
        for i in np.unique(res["src"]):
            sel = res["src"] == i
            by_industry.append({"concept": concept, "feature": plan[concept]["feature"],
                                "industry": industries[int(i)], "n_examples": int(sel.sum()),
                                "mean_self_response_plus_minus": float(response[sel].mean()),
                                "share_positive": float((response[sel] > 0).mean())})
    ids = [plan[c]["feature"] for c in results]
    stat = unique_feature_stat(sums, counts, ids)
    distinct = sorted({int(j) for j in ids if j is not None})
    if stat is None:
        rows.append({"estimand": "S8", "note": "no intervention feature"})
    else:
        rows.append({"estimand": "S8", "quantity": "ablation_contrast_equal_weight_per_feature",
                     "n_features": len(distinct), "features": " ".join(map(str, distinct)),
                     **_interval(stat, n_dates, scfg)})
    return rows, by_industry


# --------------------------------------------------------------------------- stage


def stage_diagnostics(ctx: Ctx) -> None:
    """Diagnostics on training and validation rows only (no test data, no fitting)."""
    from src.study2.analysis import _load_fits  # local import: analysis imports this module

    _require(ctx, "select")
    fits = _load_fits(ctx)
    pd.DataFrame(t3_oracle_rows(ctx)).to_csv(ctx.store.table("proxy_oracle_audit.csv"), index=False)
    post = pd.DataFrame(postcentred_rows(ctx, "train") + postcentred_rows(ctx, "val"))
    post.to_csv(ctx.store.table("postcentred_forecasts.csv"), index=False)
    cond, feat = [], []
    for split in ("train", "val"):
        c, f = masking_rows(ctx, fits, split)
        cond, feat = cond + c, feat + f
    pd.DataFrame(cond).to_csv(ctx.store.table("masked_attention_diagnostics.csv"), index=False)
    pd.DataFrame(feat).to_csv(ctx.store.table("masked_attention_features.csv"), index=False)
    scores = pd.read_csv(ctx.store.table("readout_scores_trainval.csv"))
    pd.DataFrame(seed_variability_rows(scores, ctx.cfg, "val")).to_csv(
        ctx.store.table("seed_variability.csv"), index=False)
    _mark(ctx, "diagnostics")
    print(pd.read_csv(ctx.store.table("proxy_oracle_audit.csv")).to_string(index=False))
    print(post[post.split == "val"].to_string(index=False))
    print(pd.DataFrame(cond).T.to_string())
