"""Selection, locked evaluation, and report stages of the redesigned study.

Everything fitted here (coordinate rankings, readouts, signs, control
directions) uses training rows only. Validation scores are recorded for the
researcher's review of the manifest; test data are read only by
``stage_test`` on an unlocked context.
"""

from __future__ import annotations

import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src import evaluate as ev
from src import interventions as iv
from src.models.representation_baselines import PCA
from src.select_features import matched_control_features, random_unit_directions
from src.study2 import concepts as c2
from src.study2 import readouts as ro
from src.study2 import secondary as sec
from src.study2.pipeline import (TRAINED_KINDS, Ctx, GateError, _check_gate, _mark, _require,
                                 centred_ckpt, centred_forecast, extract_split, rq1_rows)
from src.train_forecaster import predict
from src.train_sae import encode_np, load_sae, reconstruct_np
from src.utils import read_json, sha256_file, write_json

Cell = tuple[str, int, str, str]  # (model kind, seed, site, method)
WHOLE_ONLY_METHODS = ("input", "sae_recon", "sae_error")  # no sparse readouts, whole readout only


# --------------------------------------------------------------------------- features


def features(ctx: Ctx, cell: Cell, split: str) -> np.ndarray:
    """Coordinates [T, N, M] of one representation on one split.

    The "masked" kind (full model with the self-only mask applied at
    inference) is encoded with the full model's autoencoder. The "input"
    method returns each industry's own scaled 60-day window and its squares.
    """
    kind, seed, site, method = cell
    if method == "input":
        x = ctx.prep.windows(ctx.origins(split)).numpy().transpose(0, 2, 1)  # [T, N, L]
        return np.concatenate([x, x ** 2], axis=-1).astype(np.float32)
    h = ctx.store.load_act(kind, seed, site, split)
    owner = "itransformer" if kind == "masked" else kind
    if method == "raw":
        return h
    if method in ("sae_recon", "sae_error"):  # amendment B3: reconstruction and its error
        h_hat = reconstruct_np(load_sae(str(ctx.store.sae_path(owner, seed, site, f"k{ctx.k_star}"))),
                               h, ctx.device)
        return (h_hat if method == "sae_recon" else h - h_hat).astype(np.float32)
    if method == "pca":
        z = np.load(ctx.store.pca_path(owner, seed, site))
        return PCA(mean=z["mean"], components=z["components"], explained=z["explained"]).transform(h).astype(np.float32)
    tag = {"sae": f"k{ctx.k_star}", "dense_ae": "dense", "random_dict": "random"}[method]
    return encode_np(load_sae(str(ctx.store.sae_path(owner, seed, site, tag))), h, ctx.device)


def fitted_cells(ctx: Ctx) -> list[Cell]:
    """Cells for which rankings and readouts are fitted on training rows."""
    cfg, primary = ctx.cfg, ctx.primary
    prim_sites = sorted(set(cfg["primary_sites"].values()))
    cells: list[Cell] = []
    for kind in TRAINED_KINDS:
        cells += [(kind, primary, site, "sae") for site in cfg["sites"]]
        cells += [(kind, primary, site, m) for site in prim_sites
                  for m in cfg["readouts"]["methods"] if m != "sae"]
        cells += [(kind, seed, site, "sae") for seed in cfg["seeds"] if seed != primary
                  for site in prim_sites]
    cells += [("untrained", primary, site, "sae") for site in prim_sites]
    cells += [("itransformer", primary, site, "random_dict") for site in prim_sites]
    cells.append(("input", primary, "input", "input"))
    if cfg["readouts"].get("reconstruction_probes"):  # whole-representation readouts only
        cells += [(kind, primary, site, m) for kind in TRAINED_KINDS for site in prim_sites
                  for m in WHOLE_ONLY_METHODS if m != "input"]
    return cells


def scored_cells(ctx: Ctx) -> list[tuple[Cell, Cell]]:
    """Pairs of (cell to evaluate, cell whose training fit is used)."""
    pairs = [(c, c) for c in fitted_cells(ctx)]
    for site in sorted(set(ctx.cfg["primary_sites"].values())):
        pairs.append((("masked", ctx.primary, site, "sae"), ("itransformer", ctx.primary, site, "sae")))
    return pairs


def controls_for(concept: str, proxies: dict[str, np.ndarray], idx: np.ndarray) -> Optional[list[np.ndarray]]:
    """Own-history control proxies for the cross-variable concepts, otherwise None."""
    if concept in c2.CROSS_VARIABLE:
        return [proxies[name][idx] for name in c2.OWN_HISTORY]
    return None


def concept_list(ctx: Ctx) -> list[str]:
    """Primary concepts plus the true latent factor when the data are simulated."""
    return c2.CONCEPTS + (["TRUE_FACTOR"] if "TRUE_FACTOR" in ctx.proxies else [])


def _controls(ctx: Ctx, concept: str, idx: np.ndarray) -> Optional[list[np.ndarray]]:
    if concept == "TRUE_FACTOR":
        return [ctx.proxies[name][idx] for name in c2.OWN_HISTORY]
    return controls_for(concept, ctx.proxies, idx)


# --------------------------------------------------------------------------- select


def _score_rows(ctx: Ctx, fits: dict[tuple[Cell, str], dict[str, Any]], split: str) -> list[dict[str, Any]]:
    idx, rcfg = ctx.origins(split), ctx.cfg["readouts"]
    rows = []
    for cell, owner in scored_cells(ctx):
        feats = features(ctx, cell, split)
        for concept in concept_list(ctx):
            fit = fits.get((owner, concept))
            if fit is None:
                continue
            proxy = ctx.proxies[concept][idx]
            eligible = c2.eligible_mask(concept, ctx.group_ids)
            controls = _controls(ctx, concept, idx)
            for k, sub in fit["fits"].items():
                values = ro.readout_values(feats, sub)
                rows.append({"model": cell[0], "seed": cell[1], "site": cell[2], "method": cell[3],
                             "concept": concept, "k": k, "split": split,
                             "score": ro.score(values, proxy, eligible, rcfg["min_obs"]),
                             "conditional_score": (ro.score(values, proxy, eligible, rcfg["min_obs"], controls)
                                                   if controls else np.nan)})
    return rows


def _dom_direction(h: np.ndarray, proxy: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Unit difference-of-means direction: top minus bottom training quintile of a proxy."""
    rows, vals = h[:, eligible, :].reshape(-1, h.shape[-1]), proxy[:, eligible].reshape(-1)
    ok = np.isfinite(vals)
    lo, hi = np.quantile(vals[ok], [0.2, 0.8])
    d = rows[ok & (vals >= hi)].mean(axis=0) - rows[ok & (vals <= lo)].mean(axis=0)
    return (d / max(np.linalg.norm(d), 1e-12)).astype(np.float32)


def offdiagonal_check(ctx: Ctx, kind: str, site: str, split: str) -> float:
    """Largest change in other tokens' forecasts after a single-token change at ``site``."""
    idx = ctx.origins(split)[:32]
    model = ctx.model(kind, ctx.primary)
    d = ctx.cfg["forecaster"]["d_model"]
    src = np.arange(len(idx)) % len(ctx.prep.industries)
    _, deltas = iv.intervention_deltas(model, ctx.prep.windows(idx), src, np.ones(len(idx)),
                                       random_unit_directions(1, d, [2026, 0]), [1.0], site, ctx.scale, ctx.device)
    return iv.max_offdiagonal(deltas, src)


def stage_select(ctx: Ctx) -> None:
    """Fit rankings and readouts on training rows; record validation scores and the manifest."""
    _require(ctx, "sae")
    cfg, rcfg, icfg = ctx.cfg, ctx.cfg["readouts"], ctx.cfg["interventions"]
    tr = ctx.origins("train")
    fits: dict[tuple[Cell, str], dict[str, Any]] = {}
    summary = []
    for cell in fitted_cells(ctx):
        feats = features(ctx, cell, "train")
        flat = feats.reshape(-1, feats.shape[-1])
        if cell[3] in ("sae", "random_dict"):
            rate = (flat > 0).mean(axis=0)
            allowed = (rate >= rcfg["min_active"]) & (rate <= rcfg["max_active"])
        else:
            allowed = flat.std(axis=0) > 0
        ks = [k for k in rcfg["ks"] if k <= int(allowed.sum())]
        rank_cache: dict[Any, np.ndarray] = {}  # feature ranks are shared by all concepts of a cell
        for concept in concept_list(ctx):
            eligible = c2.eligible_mask(concept, ctx.group_ids)
            controls = _controls(ctx, concept, tr)
            whole_only = cell[3] in WHOLE_ONLY_METHODS
            if controls and rcfg.get("conditional_fit", "registered") == "residual_greedy":
                # Amendment B3: the readout is fitted to the conditional part of the proxy.
                fit = ro.residual_greedy_readouts(feats, ctx.proxies[concept][tr], eligible, controls,
                                                  [] if whole_only else ks, rcfg["min_obs"],
                                                  None if whole_only else allowed, rcfg["ridge_all"],
                                                  rank_cache)
            elif whole_only:  # reference readout on the whole representation only
                fit = ro.sparse_readouts(feats, ctx.proxies[concept][tr], eligible, None, [],
                                         rcfg["min_obs"], None, rcfg["ridge_all"], rank_cache)
            else:
                fit = ro.sparse_readouts(feats, ctx.proxies[concept][tr], eligible,
                                         controls, ks, rcfg["min_obs"], allowed,
                                         rcfg["ridge_all"], rank_cache)
            fits[(cell, concept)] = fit
            summary.append({"model": cell[0], "seed": cell[1], "site": cell[2], "method": cell[3],
                            "concept": concept, "n_candidates": int(allowed.sum()),
                            "top": [int(j) for j in fit["order"][:8]],
                            "top_train_scores": [float(fit["scores"][j]) for j in fit["order"][:8]],
                            "top1": fit["top1"], "sign": fit["sign"],
                            "fit_rule": fit.get("fit_rule", "registered"),
                            "greedy": fit.get("greedy")})
    sel = ctx.store.selection_dir()
    with open(sel / "readouts.pkl", "wb") as handle:
        pickle.dump(fits, handle)
    scores = pd.DataFrame(_score_rows(ctx, fits, "train") + _score_rows(ctx, fits, "val"))
    scores.to_csv(ctx.store.table("readout_scores_trainval.csv"), index=False)

    # Intervention set-up for the full model at the intervention site (primary seed).
    site, primary = icfg["site"], ctx.primary
    cell: Cell = ("itransformer", primary, site, "sae")
    sae = load_sae(str(ctx.store.sae_path("itransformer", primary, site, f"k{ctx.k_star}")))
    z_train = features(ctx, cell, "train")
    h_train = ctx.store.load_act("itransformer", primary, site, "train")
    top = {c: fits[(cell, c)]["top1"] for c in c2.CONCEPTS}
    exclude = {j for j in top.values() if j is not None}
    controls: dict[str, np.ndarray] = {}
    plan = {}
    for ci, concept in enumerate(c2.CONCEPTS):
        j = top[concept]
        eligible = c2.eligible_mask(concept, ctx.group_ids)
        controls[f"random__{concept}"] = random_unit_directions(
            icfg["n_random_directions"], h_train.shape[-1], [icfg["sample_seed"], primary, ci])
        controls[f"dom__{concept}"] = _dom_direction(h_train, ctx.proxies[concept][tr], eligible)
        matched = (matched_control_features(z_train, j, exclude, icfg["n_matched_features"], rcfg)
                   if j is not None else [])
        controls[f"matched__{concept}"] = np.asarray(matched, dtype=np.int64)
        if j is not None:
            controls[f"direction__{concept}"] = sae.direction(j).detach().cpu().numpy()
        plan[concept] = {"feature": j, "sign": fits[(cell, concept)]["sign"], "matched": matched}
    np.savez(sel / "controls.npz", **controls)
    checks = {"twin_offdiagonal_max": offdiagonal_check(ctx, "twin", site, "val"),
              "final_block_offdiagonal_max": offdiagonal_check(ctx, "itransformer",
                                                               icfg["negative_control_site"], "val"),
              "tolerance": icfg["offdiag_tolerance"]}
    if max(checks["twin_offdiagonal_max"], checks["final_block_offdiagonal_max"]) > icfg["offdiag_tolerance"]:
        raise RuntimeError(f"Instrumentation control failed: {checks}. Fix before continuing.")
    k_conf = rcfg["k_confirmatory"]
    val = scores[(scores.split == "val") & (scores.seed == primary) & (scores.method == "sae")
                 & (scores.k == k_conf)]
    manifest = {
        "run_name": cfg["run_name"], "k_star": ctx.k_star, "k_confirmatory": k_conf,
        "primary_seed": primary, "primary_sites": cfg["primary_sites"],
        "fitted_on": "training rows only (rankings, readouts, signs, control directions)",
        "conditional_fit": rcfg.get("conditional_fit", "registered"),
        "reused_run": ctx.reuse,
        "readouts_sha256": sha256_file(sel / "readouts.pkl"),
        "controls_sha256": sha256_file(sel / "controls.npz"),
        "checkpoints_sha256": {f"{k}|{s}": sha256_file(ctx.store.ckpt(k, s))
                               for k in TRAINED_KINDS for s in cfg["seeds"]},
        "independent_checkpoints_sha256": {str(seed): sha256_file(centred_ckpt(ctx, seed))
                                           for seed in cfg["seeds"] if centred_ckpt(ctx, seed).exists()},
        "intervention_plan": plan, "instrumentation_checks": checks,
        "validation_scores_primary": val.drop(columns=["split", "seed", "method", "k"]).to_dict("records"),
        "rankings": summary, "thresholds": cfg["thresholds"],
        **({"secondary_analyses": {
            "amendment": "B4", "status": "descriptive; outside the family of eight confirmatory tests",
            "estimands": sec.ESTIMANDS, "concepts": c2.CROSS_VARIABLE,
            "interval": "two-sided 95% percentile interval, paired moving-block bootstrap over dates",
            "statistics": cfg["statistics"], "seeds": cfg["seeds"],
            "tables": ["secondary_contrasts_test.csv", "intervention_secondary_test.csv",
                       "intervention_by_industry_test.csv", "postcentred_forecasts_test.csv",
                       "masked_attention_diagnostics_test.csv", "masked_attention_features_test.csv",
                       "seed_variability_test.csv"],
            "independent_run": cfg.get("independent_run")}} if cfg.get("b4") else {}),
        "note": "Validation scores are for review only; nothing was fitted or chosen on them here.",
    }
    write_json(sel / "manifest.json", manifest)
    _mark(ctx, "select")
    print(val.to_string(index=False))


# --------------------------------------------------------------------------- test


def _load_fits(ctx: Ctx) -> dict[tuple[Cell, str], dict[str, Any]]:
    sel = ctx.store.selection_dir()
    manifest = read_json(sel / "manifest.json")
    if (sha256_file(sel / "readouts.pkl") != manifest["readouts_sha256"]
            or sha256_file(sel / "controls.npz") != manifest["controls_sha256"]):
        raise GateError("Frozen readouts or controls differ from the manifest.")
    for key, sha in manifest["checkpoints_sha256"].items():
        kind, seed = key.split("|")
        if sha256_file(ctx.store.ckpt(kind, int(seed))) != sha:
            raise GateError(f"Checkpoint {key} differs from the manifest.")
    for seed, sha in manifest.get("independent_checkpoints_sha256", {}).items():
        if sha256_file(centred_ckpt(ctx, int(seed))) != sha:
            raise GateError(f"Independent baseline checkpoint (seed {seed}) differs from the manifest.")
    with open(sel / "readouts.pkl", "rb") as handle:
        return pickle.load(handle)


def attention_alignment(ctx: Ctx, split: str, n_origins: int = 200) -> list[dict[str, Any]]:
    """Descriptive rank agreement between attention weights and pairwise input statistics."""
    model = ctx.model("itransformer", ctx.primary)
    idx = ctx.origins(split)
    idx = idx[np.linspace(0, len(idx) - 1, min(n_origins, len(idx))).astype(int)]
    x = ctx.prep.windows(idx).to(ctx.device)  # [B, L, N]
    weights = []
    with torch.inference_mode():
        h = model.embedding(x.transpose(1, 2))
        for block in model.blocks:
            a, w = block.attention(h, h, h, need_weights=True, average_attn_weights=True)
            weights.append(w.cpu().numpy())
            h = block.norm1(h + a)
            h = block.norm2(h + block.ffn(h))
    xn = x.cpu().numpy()
    n = xn.shape[2]
    off = ~np.eye(n, dtype=bool)
    log_vol = np.log(np.sqrt((xn ** 2).mean(axis=1)) + 1e-8)  # [B, N], on scaled returns
    rows = []
    for l, w in enumerate(weights, start=1):
        r_corr, r_vol = [], []
        for b in range(len(idx)):
            corr = np.corrcoef(xn[b].T)
            sim = -np.abs(log_vol[b][:, None] - log_vol[b][None, :])
            r_corr.append(spearmanr(w[b][off], corr[off])[0])
            r_vol.append(spearmanr(w[b][off], sim[off])[0])
        rows.append({"block": l, "split": split, "n_origins": len(idx),
                     "mean_spearman_with_return_correlation": float(np.nanmean(r_corr)),
                     "mean_spearman_with_volatility_similarity": float(np.nanmean(r_vol)),
                     "mean_self_attention_weight": float(np.mean([np.diag(m).mean() for m in w]))})
    return rows


def stage_test(ctx: Ctx) -> None:
    """Single locked evaluation on the held-out split."""
    _require(ctx, "select")
    _check_gate(ctx, "manifest")
    if not ctx.store.unlocked:
        raise GateError("The test stage needs an unlocked context (--unlock-test).")
    cfg, rcfg, icfg, scfg, thr = (ctx.cfg, ctx.cfg["readouts"], ctx.cfg["interventions"],
                                  ctx.cfg["statistics"], ctx.cfg["thresholds"])
    fits = _load_fits(ctx)
    prep, primary, idx = ctx.prep, ctx.primary, ctx.origins("test")
    n_dates, min_obs = len(idx), rcfg["min_obs"]
    extract_split(ctx, "test")

    # Forecast accuracy on test.
    y, persist = prep.targets[idx], ctx.proxies["E_REL_VOL"][idx]
    frows = []
    for kind in TRAINED_KINDS + ["masked"]:
        for seed in (cfg["seeds"] if kind != "masked" else [primary]):
            pred = predict(ctx.model(kind, seed), prep, idx, ctx.device, ctx.scale)
            err = (y - pred) ** 2
            frows.append({"model": kind, "seed": seed, "mse": float(err.mean()),
                          "r2_vs_zero": float(1 - err.sum() / (y ** 2).sum()),
                          "r2_vs_persistence": float(1 - err.sum() / ((y - persist) ** 2).sum())})
    frows.append({"model": "persistence", "seed": None, "mse": float(((y - persist) ** 2).mean())})
    for seed in cfg["seeds"]:  # secondary baseline of amendment B3, if it was trained
        if centred_ckpt(ctx, seed).exists():
            err = (y - centred_forecast(ctx, seed, idx)) ** 2
            frows.append({"model": "independent_centred", "seed": seed, "mse": float(err.mean()),
                          "r2_vs_zero": float(1 - err.sum() / (y ** 2).sum()),
                          "r2_vs_persistence": float(1 - err.sum() / ((y - persist) ** 2).sum())})
    pd.DataFrame(frows).to_csv(ctx.store.table("forecast_metrics_test.csv"), index=False)

    # RQ1 on test (H1 is descriptive).
    k_star, cross_site, temporal_site = ctx.k_star, cfg["primary_sites"]["cross"], cfg["primary_sites"]["temporal"]
    rq1 = []
    for kind in TRAINED_KINDS:
        for site in cfg["sites"]:
            rq1 += rq1_rows(ctx, kind, primary, site, "test",
                            [f"k{k}" for k in cfg["sae"]["k_grid"]] + ["dense", "random"], cfg["sae"]["pca_q"])
    rq1 = pd.DataFrame(rq1)
    rq1.to_csv(ctx.store.table("sae_metrics_test.csv"), index=False)
    h1 = rq1[(rq1.model == "itransformer") & (rq1.site == cross_site) & (rq1.method == "sae")
             & (rq1.k == k_star)].iloc[0]
    h1_record = {"site": cross_site, "k": k_star, "rel_mse_degradation": float(h1.rel_mse_degradation),
                 "drift_norm": float(h1.drift_norm), "recon_r2": float(h1.recon_r2_vs_train_mean),
                 "met": bool(h1.rel_mse_degradation <= thr["h1_rel_mse"] and h1.drift_norm <= thr["h1_drift"])}

    # Readout scores on test for every fitted cell.
    scores = pd.DataFrame(_score_rows(ctx, fits, "test"))
    scores.to_csv(ctx.store.table("readout_scores_test.csv"), index=False)

    k_conf = rcfg["k_confirmatory"]
    cache: dict[Cell, np.ndarray] = {}

    def values(cell: Cell, concept: str, k: Any = k_conf, owner: Optional[Cell] = None) -> Optional[np.ndarray]:
        fit = fits.get((owner or cell, concept))
        if fit is None or k not in fit["fits"]:
            return None
        if cell not in cache:
            cache[cell] = features(ctx, cell, "test")
        return ro.readout_values(cache[cell], fit["fits"][k])

    def plain_stat(cell: Cell, concept: str):
        v = values(cell, concept)
        if v is None:
            return None
        return ev.assoc_stat(v, ctx.proxies[concept][idx], c2.eligible_mask(concept, ctx.group_ids), 1, min_obs)

    def cond_stat(cell: Cell, concept: str, owner: Optional[Cell] = None):
        v = values(cell, concept, owner=owner)
        if v is None:
            return None
        return ro.partial_stat(v, ctx.proxies[concept][idx], _controls(ctx, concept, idx),
                               c2.eligible_mask(concept, ctx.group_ids), min_obs)

    def difference(a, b):
        return None if a is None or b is None else (lambda i: a(i) - b(i))

    full_t: Cell = ("itransformer", primary, temporal_site, "sae")
    full_c: Cell = ("itransformer", primary, cross_site, "sae")
    twin_c: Cell = ("twin", primary, cross_site, "sae")

    # Interventions on the frozen top-ranked feature of every concept.
    plan = read_json(ctx.store.selection_dir() / "manifest.json")["intervention_plan"]
    ctrl = np.load(ctx.store.selection_dir() / "controls.npz")
    model = ctx.model("itransformer", primary)
    z_test = features(ctx, full_c if icfg["site"] == cross_site else ("itransformer", primary, icfg["site"], "sae"), "test")
    sae = load_sae(str(ctx.store.sae_path("itransformer", primary, icfg["site"], f"k{k_star}")))
    results, summaries, contrasts, dom_rows = {}, [], {}, []
    for concept in c2.CONCEPTS:
        j = plan[concept]["feature"]
        if j is None:
            results[concept], contrasts[concept] = None, None
            continue
        matched = [(sae.direction(m).detach().cpu().numpy(), z_test[:, :, m]) for m in plan[concept]["matched"]]
        res = ev.run_concept_interventions(
            model, prep, idx, z_test[:, :, j], ctx.proxies[concept][idx],
            c2.eligible_mask(concept, ctx.group_ids), ctrl[f"direction__{concept}"],
            ctrl[f"random__{concept}"], matched, icfg, ctx.scale, ctx.device)
        results[concept] = res
        if res is None:
            contrasts[concept] = None
            continue
        contrasts[concept] = (ev.ablation_contrast(res, icfg["alphas"]), res["rows"])
        for row in ev.summarize_interventions(res, icfg["alphas"]):
            row.pop("self_abs_relative_to_clean", None)  # not meaningful for a real-valued target
            summaries.append({"concept": concept, "feature": j, "sign": plan[concept]["sign"],
                              "activation_coverage": res["activation_coverage"], **row})
        _, d_dom = iv.intervention_deltas(model, prep.windows(idx[res["rows"]]), res["src"], res["coef"],
                                          ctrl[f"dom__{concept}"][None, :], icfg["alphas"], icfg["site"],
                                          ctx.scale, ctx.device)
        signed = iv.effect_measures(d_dom, res["src"])["self_signed"][:, 0, :]
        a_pos, a_neg = icfg["alphas"].index(1.0), icfg["alphas"].index(-1.0)
        dom_rows.append({"concept": concept, "direction": "difference_of_means",
                         "mean_self_response_plus_minus": float((signed[:, a_pos] - signed[:, a_neg]).mean())})
    pd.DataFrame(summaries).to_csv(ctx.store.table("intervention_summary_test.csv"), index=False)
    pd.DataFrame(dom_rows).to_csv(ctx.store.table("intervention_dom_test.csv"), index=False)
    sums, counts = ev.h3a_arrays(contrasts, n_dates)
    h3a = ev.h3a_stat(sums, counts) if counts.sum() > 0 else None
    sign_t1, sign_c1 = plan["T1"]["sign"], plan["C1"]["sign"]
    h3b_t1, share_t1 = ev.h3b_stat(results["T1"], sign_t1, icfg["alphas"], n_dates)
    h3b_c1, share_c1 = ev.h3b_stat(results["C1"], None if sign_c1 is None else -sign_c1,
                                   icfg["alphas"], n_dates)

    family = (
        [("H2a", c, plain_stat(full_t, c), thr["rho_temporal"]) for c in c2.OWN_HISTORY]
        + [("H2b", c, difference(cond_stat(full_c, c), cond_stat(twin_c, c)), thr["rho_context"])
           for c in c2.CROSS_VARIABLE]
        + [("H3a", "ablation versus random directions", h3a, 0.0),
           ("H3b", "T1 steering", h3b_t1, 0.0), ("H3b", "C1 steering", h3b_c1, 0.0)]
    )

    def evaluate_family(block: int) -> pd.DataFrame:
        tests = [{"hypothesis": h, "subtest": s, "threshold": t, **ev.run_test(stat, n_dates, scfg, block)}
                 for h, s, stat, t in family]
        return pd.DataFrame(ev.hypothesis_table(tests, thr["alpha_level"]))

    table = evaluate_family(scfg["block_length"])
    table["block_length"] = scfg["block_length"]
    table.to_csv(ctx.store.table("hypothesis_tests.csv"), index=False)
    sens = []
    for block in scfg["sensitivity_block_lengths"]:
        frame = evaluate_family(block)
        frame["block_length"] = block
        sens.append(frame)
    if sens:
        pd.concat(sens).to_csv(ctx.store.table("hypothesis_tests_block_sensitivity.csv"), index=False)
    overall = pd.DataFrame(ev.summarize_hypotheses(table.to_dict("records")))
    overall.to_csv(ctx.store.table("hypothesis_summary.csv"), index=False)

    # Secondary: SAE minus each baseline at the confirmatory readout size, primary sites.
    paired = []
    for concept in c2.CONCEPTS:
        cross = concept in c2.CROSS_VARIABLE
        site = cross_site if cross else temporal_site
        make = cond_stat if cross else plain_stat
        base_cell: Cell = ("itransformer", primary, site, "sae")
        others = [(("itransformer", primary, site, m), None) for m in rcfg["methods"] if m != "sae"]
        others += [(("itransformer", primary, site, "random_dict"), None),
                   (("untrained", primary, site, "sae"), None)]
        if cross:
            others.append((("masked", primary, site, "sae"), base_cell))
        for cell, owner in others:
            other = cond_stat(cell, concept, owner) if cross else plain_stat(cell, concept)
            paired.append({"concept": concept, "site": site, "comparison": f"sae minus {cell[0]}:{cell[3]}",
                           "conditional": cross,
                           **ev.run_test(difference(make(base_cell, concept), other), n_dates, scfg)})
    pd.DataFrame(paired).to_csv(ctx.store.table("paired_comparisons_test.csv"), index=False)

    # Secondary: selectivity of the confirmatory readouts against every proxy.
    sel_rows = []
    for concept in c2.CONCEPTS:
        cell = full_c if concept in c2.CROSS_VARIABLE else full_t
        v = values(cell, concept)
        if v is None:
            continue
        for other in c2.CONCEPTS:
            sel_rows.append({"readout_for": concept, "site": cell[2], "proxy": other,
                             "score": ro.score(v, ctx.proxies[other][idx],
                                               c2.eligible_mask(other, ctx.group_ids), min_obs)})
    pd.DataFrame(sel_rows).to_csv(ctx.store.table("selectivity_test.csv"), index=False)
    pd.DataFrame(attention_alignment(ctx, "test")).to_csv(ctx.store.table("attention_alignment_test.csv"), index=False)

    if cfg.get("b4"):  # amendment B4: descriptive secondary analyses, no selection or fitting
        pd.DataFrame(sec.contrast_rows(ctx, fits, "test", features)).to_csv(
            ctx.store.table("secondary_contrasts_test.csv"), index=False)
        s_rows, s_ind = sec.intervention_rows(results, plan, sums, counts, icfg["alphas"], n_dates, scfg,
                                              list(prep.industries))
        pd.DataFrame(s_rows).to_csv(ctx.store.table("intervention_secondary_test.csv"), index=False)
        pd.DataFrame(s_ind).to_csv(ctx.store.table("intervention_by_industry_test.csv"), index=False)
        pd.DataFrame(sec.postcentred_rows(ctx, "test")).to_csv(
            ctx.store.table("postcentred_forecasts_test.csv"), index=False)
        m_cond, m_feat = sec.masking_rows(ctx, fits, "test")
        pd.DataFrame(m_cond).to_csv(ctx.store.table("masked_attention_diagnostics_test.csv"), index=False)
        pd.DataFrame(m_feat).to_csv(ctx.store.table("masked_attention_features_test.csv"), index=False)
        pd.DataFrame(sec.seed_variability_rows(scores, cfg, "test")).to_csv(
            ctx.store.table("seed_variability_test.csv"), index=False)

    checks = {"twin_offdiagonal_max": offdiagonal_check(ctx, "twin", icfg["site"], "test"),
              "final_block_offdiagonal_max": offdiagonal_check(ctx, "itransformer",
                                                               icfg["negative_control_site"], "test")}
    write_json(ctx.run_dir / "test_summary.json",
               {"h1": h1_record, "h3b_share_expected_direction": {"T1": share_t1, "C1": share_c1},
                "h3a_empty_denominator_frac": ev.h3a_empty_denominator_frac(counts, scfg),
                "instrumentation_checks": checks, "n_test_origins": n_dates,
                "confirmatory": not (ctx.secondary or ctx.smoke)})
    _mark(ctx, "test")
    print(table[["hypothesis", "subtest", "estimate", "ci_low", "ci_high", "p_raw", "p_holm", "decision"]]
          .to_string(index=False))
    print(f"H1 (descriptive): {h1_record}")


# --------------------------------------------------------------------------- report


def _md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def stage_report(ctx: Ctx) -> None:
    """Write a Markdown summary of the tables produced so far."""
    tables = ctx.run_dir / "tables"
    label = ("SMOKE RUN, NOT EVIDENCE" if ctx.smoke else
             "Secondary run (robustness or positive control), not confirmatory" if ctx.secondary else
             "Main run")
    parts = [f"# Run summary: {ctx.cfg['run_name']}", "", label, ""]
    for title, name, query in [
        ("Forecast accuracy (validation)", "forecast_metrics.csv", "split == 'val'"),
        ("Forecast accuracy (test)", "forecast_metrics_test.csv", None),
        ("Hypothesis tests (test)", "hypothesis_tests.csv", None),
        ("Hypothesis summary (test)", "hypothesis_summary.csv", None),
        ("Paired comparisons (test)", "paired_comparisons_test.csv", None),
        ("Intervention summary (test)", "intervention_summary_test.csv", "control == 'targeted'"),
        ("Attention alignment (test)", "attention_alignment_test.csv", None),
    ]:
        path = tables / name
        if path.exists():
            frame = pd.read_csv(path)
            parts += [f"## {title}", "", _md(frame.query(query) if query else frame), ""]
    for name in ("gates.json", "k_choice.json", "test_summary.json"):
        path = ctx.run_dir / name
        if path.exists():
            parts += [f"## {name}", "", "```", str(read_json(path)), "```", ""]
    (ctx.run_dir / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {ctx.run_dir / 'summary.md'}")
