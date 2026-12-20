"""Staged development pipeline of Study 3 (Revision 3 plan of 2026-12-11).

Usage:
    python -m src.study3.pipeline --config configs/study3/main.yaml --stage <stage>

Stages, in order: prepare, forecast, audit, extract, sae, probes,
interventions, sensitivity, inference. ``approve`` records the researcher's
approval of the forecast gate and is run only on the researcher's explicit
instruction.

Everything here is development on training and validation origins. Study 3
datasets contain no test split, and no result of this pipeline is
confirmatory. Stages after ``forecast`` refuse to run for a main
configuration until the gate record ``gates.json`` has passed and its hash has
been approved; configurations with ``secondary: true`` (historical folds and
simulated controls) record the gate outcome and continue, as in Study 2.

Revision 4 (decision D5): a configuration with ``reuse_run`` reads the frozen
forecasters and the prepared data of that earlier run, never retrains them,
and writes to its own output directory. A main run whose gate failed may
continue only if ``preregistration/study3_overrides.json`` holds an
exploratory override for the reused run and its exact gate record. The gate
record itself is never altered.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import rankdata, spearmanr

from src import interventions as iv
from src.data import Prepared, load_prepared
from src.extract_activations import extract
from src.models.representation_baselines import PCA, reconstruction_r2
from src.statistics import (association, block_bootstrap_indices, partial_association)
from src.study2 import readouts as rd
from src.study2.pipeline import load_study_config
from src.study3 import concepts as c3
from src.study3 import data as data3
from src.study3 import diagnostics as dg
from src.study3.baselines import reference_forecasts
from src.study3.targets import row_stats, window_corr
from src.train_forecaster import load_forecaster, predict, train_forecaster
from src.train_sae import encode_np, latent_stats, load_sae, reconstruct_np, save_sae, train_sae
from src.utils import (env_info, get_device, read_json, set_seed, sha256_file, sha256_obj, utc_now,
                       write_json)

APPROVALS = Path("preregistration") / "approvals_study3.json"
OVERRIDES = Path("preregistration") / "study3_overrides.json"
UPSTREAM = ("prepare", "forecast")
UPSTREAM_KEYS = ("data", "forecaster", "seeds", "primary_seed", "baselines", "gates")
KINDS = ["itransformer", "twin"]
ORDER = ["prepare", "forecast", "audit", "extract", "sae", "probes", "interventions", "sensitivity",
         "inference"]
Cell = tuple[str, int, str, str]  # (model kind, seed, site, method)


class GateError(RuntimeError):
    """Raised when a stage is requested before its prerequisite or approval."""


class Ctx:
    """Run context: configuration, paths, device, and lazily loaded data."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.run_dir = Path("outputs") / cfg["run_name"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.reuse = cfg.get("reuse_run")
        self.upstream_dir = Path("outputs") / self.reuse if self.reuse else self.run_dir
        self.relative_c1 = cfg["concepts"].get("c1", "absolute") == "relative"
        self.processed = Path(cfg["data"]["processed_dir"])
        self.device = get_device(cfg.get("device", "auto"))
        self.secondary = bool(cfg.get("secondary", False))
        self.primary = int(cfg["primary_seed"])
        self._prep: Optional[Prepared] = None
        self._proxies: Optional[dict[str, np.ndarray]] = None

    @property
    def prep(self) -> Prepared:
        if self._prep is None:
            self._prep = load_prepared(self.processed)
        return self._prep

    @property
    def proxies(self) -> dict[str, np.ndarray]:
        if self._proxies is None:
            z = np.load(self.processed / "concepts.npz")
            proxies = {name: z[name] for name in z.files}
            if self.relative_c1:  # Revision 4: C1 relative to its cross-sectional mean
                proxies["C1_ABS"] = proxies["C1"]
                proxies["C1"] = c3.relative(proxies["C1"])
            self._proxies = proxies
        return self._proxies

    @property
    def concepts(self) -> list[str]:
        """The five concepts, plus descriptive extras: the absolute variant of C1 when C1
        is relative, and the planted state when the data are simulated."""
        return c3.CONCEPTS + [c for c in ("C1_ABS", "TRUE_STATE") if c in self.proxies]

    def origins(self, split: str) -> np.ndarray:
        if split not in ("train", "val"):
            raise GateError("Study 3 reads training and validation origins only.")
        return self.prep.origins[split]

    def ckpt(self, kind: str, seed: int) -> Path:
        return self.upstream_dir / "checkpoints" / f"forecaster_{kind}_seed{seed}.pt"

    def model(self, kind: str, seed: int, branch_sites: bool = False):
        model = load_forecaster(str(self.ckpt(kind, seed)), self.device)[0]
        model.branch_sites = branch_sites
        return model

    def act_path(self, kind: str, seed: int, site: str, split: str) -> Path:
        return self.run_dir / "activations" / f"{kind}_seed{seed}" / f"{site}__{split}.npy"

    def act(self, kind: str, seed: int, site: str, split: str) -> np.ndarray:
        return np.load(self.act_path(kind, seed, site, split))

    def sae_path(self, kind: str, seed: int, site: str) -> Path:
        return self.run_dir / "checkpoints" / "sae" / f"{kind}_seed{seed}" / f"{site}__k{self.cfg['sae']['k']}.pt"

    def pca(self, kind: str, seed: int, site: str) -> PCA:
        z = np.load(self.sae_path(kind, seed, site).with_name(f"{site}__pca.npz"))
        return PCA(mean=z["mean"], components=z["components"], explained=z["explained"])

    def table(self, name: str) -> Path:
        path = self.run_dir / "tables" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def sites(self, kind: str) -> list[str]:
        """Extraction sites of a model kind (the twin has no peer message)."""
        s = self.cfg["sites"]
        return s["residual"] + (s["branch"] if kind == "itransformer" else [])

    def cells(self) -> list[tuple[str, int, str]]:
        return [(kind, seed, site) for kind in KINDS for seed in self.cfg["seeds"]
                for site in self.sites(kind)]

    def concept_sites(self, concept: str) -> list[str]:
        """Sites at which a concept is analysed; the first is its primary site."""
        s = self.cfg["sites"]
        if concept in c3.OWN_HISTORY:
            return [s["primary_temporal"]]
        if concept not in c3.CONCEPTS:  # descriptive extras follow the relational sites
            concept = "C1"
        return [s["primary_relational"]] + s["branch"]


# --------------------------------------------------------------------------- markers and gate


def _mark(ctx: Ctx, stage: str, extra: Optional[dict[str, Any]] = None) -> None:
    write_json(ctx.run_dir / "_stages" / f"{stage}.json",
               {"utc": utc_now(), "git_commit": os.environ.get("CODE_COMMIT") or env_info()["git_commit"],
                "config_sha256": sha256_obj(ctx.cfg), **(extra or {})})
    with open(ctx.run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(ctx.cfg, handle, sort_keys=False)


def _require(ctx: Ctx, stage: str) -> None:
    if ctx.reuse and stage in UPSTREAM:
        marker, source = ctx.upstream_dir / "_stages" / f"{stage}.json", ctx.upstream_dir / "config.yaml"
        if not marker.exists() or not source.exists():
            raise GateError(f"Stage '{stage}' has not completed for the reused run '{ctx.reuse}'.")
        with open(source, encoding="utf-8") as handle:
            source_cfg = yaml.safe_load(handle)
        if read_json(marker)["config_sha256"] != sha256_obj(source_cfg):
            raise GateError(f"The configuration of the reused run '{ctx.reuse}' changed after '{stage}'.")
        changed = [k for k in UPSTREAM_KEYS if source_cfg.get(k) != ctx.cfg.get(k)]
        if changed:
            raise GateError(f"Run '{ctx.cfg['run_name']}' differs from the reused run in {changed}; "
                            "its forecasters cannot be reused.")
        return
    marker = ctx.run_dir / "_stages" / f"{stage}.json"
    if not marker.exists():
        raise GateError(f"Stage '{stage}' has not completed for run '{ctx.cfg['run_name']}'.")
    if read_json(marker)["config_sha256"] != sha256_obj(ctx.cfg):
        raise GateError(f"The configuration changed after stage '{stage}'; rerun it.")


def _check_forecast_gate(ctx: Ctx) -> None:
    """Main runs need a passed and approved gate record; secondary runs continue."""
    _require(ctx, "forecast")
    if ctx.secondary:
        return
    path = ctx.upstream_dir / "gates.json"
    sha = sha256_file(path)
    if not read_json(path)["passed"]:
        overrides = read_json(OVERRIDES) if OVERRIDES.exists() else []
        if any(o["run_name"] == ctx.upstream_dir.name and o["gate_sha256"] == sha for o in overrides):
            return  # exploratory override (decision D5); the gate record stays failed
        raise GateError("The forecast gate failed. Stop and review the task with the researcher.")
    records = read_json(APPROVALS) if APPROVALS.exists() else []
    if not any(r["sha256"] == sha and r["run_name"] == ctx.upstream_dir.name for r in records):
        raise GateError(f"The forecast gate record {path} is not approved. The researcher must review "
                        "it; then record approval with --stage approve --approved-by NAME.")


def stage_approve(ctx: Ctx, approved_by: str) -> None:
    """Record the researcher's approval of the forecast gate record."""
    path = ctx.run_dir / "gates.json"
    if not path.exists():
        raise GateError(f"Nothing to approve: {path} does not exist.")
    records = read_json(APPROVALS) if APPROVALS.exists() else []
    records.append({"gate": "forecast", "run_name": ctx.cfg["run_name"], "file": str(path),
                    "sha256": sha256_file(path), "approved_by": approved_by, "approved_utc": utc_now(),
                    "git_commit": env_info()["git_commit"]})
    write_json(APPROVALS, records)
    print(f"Recorded approval of the forecast gate of {ctx.cfg['run_name']} by {approved_by}.")


# --------------------------------------------------------------------------- prepare


def stage_prepare(ctx: Ctx) -> None:
    """Build the dataset, the correlation target, and the five proxies."""
    if ctx.reuse:
        raise GateError("This run reuses a prepared dataset; the prepare stage is not available.")
    audit = data3.prepare(ctx.cfg["data"], ctx.cfg["concepts"], ctx.processed)
    pd.DataFrame(audit["splits"]).to_csv(ctx.table("data_audit.csv"), index=False)
    tr = ctx.origins("train")
    names = [n for n in ctx.proxies if n != "H20"]
    corr = np.zeros((len(names), len(names)))
    for a, na in enumerate(names):  # mean within-industry Spearman on training origins
        for b, nb in enumerate(names):
            corr[a, b] = association(ctx.proxies[na][tr], ctx.proxies[nb][tr],
                                     np.ones(len(ctx.prep.industries), dtype=bool), 50)[0] if a != b else 1.0
    pd.DataFrame(corr, index=names, columns=names).to_csv(ctx.table("proxy_correlations_train.csv"))
    _mark(ctx, "prepare")
    print(pd.DataFrame(audit["splits"]).to_string(index=False))
    print(pd.DataFrame(corr, index=names, columns=names).round(3).to_string())


# --------------------------------------------------------------------------- forecast


def _metrics(name: str, seed: Any, split: str, y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    err = (y - pred) ** 2
    return {"model": name, "seed": seed, "split": split, "mse": float(err.mean()),
            "rmse": float(np.sqrt(err.mean())), "mae": float(np.abs(y - pred).mean()),
            "pearson": float(np.corrcoef(y.ravel(), pred.ravel())[0, 1]) if pred.std() > 0 else np.nan,
            "spearman": float(spearmanr(y.ravel(), pred.ravel())[0]) if pred.std() > 0 else np.nan,
            "frac_outside_unit": float((np.abs(pred) > 1).mean()), "n_origins": int(y.shape[0])}


def gate_record(val_mse: dict[str, float], seeds: list[int], primary: int, min_gain: float) -> dict[str, Any]:
    """Evaluate the forecast gate of the Revision 3 plan from validation errors.

    The gate passes if (a) the mean error of the full model over the seeds is
    below both persistence references, (b) the primary seed is below the
    stronger of the two, and (c) the full model is below the twin on every
    seed with a mean relative improvement of at least ``min_gain``.

    Args:
        val_mse: Validation mean squared error keyed by ``persistence_20``,
            ``persistence_60``, ``itransformer|<seed>``, ``twin|<seed>``.
        seeds: Forecaster seeds.
        primary: Primary seed.
        min_gain: Minimum mean relative improvement over the twin.

    Returns:
        The gate record with each condition and the overall outcome.
    """
    full = [val_mse[f"itransformer|{s}"] for s in seeds]
    twin = [val_mse[f"twin|{s}"] for s in seeds]
    stronger = min(val_mse["persistence_20"], val_mse["persistence_60"])
    weaker = max(val_mse["persistence_20"], val_mse["persistence_60"])
    gains = [1 - f / t for f, t in zip(full, twin)]
    cond = {"mean_full_beats_both_persistence": bool(np.mean(full) < stronger and np.mean(full) < weaker),
            "primary_seed_beats_stronger_persistence": bool(val_mse[f"itransformer|{primary}"] < stronger),
            "full_beats_twin_every_seed": bool(all(g > 0 for g in gains)),
            "mean_context_gain_at_least_min": bool(np.mean(gains) >= min_gain)}
    return {"conditions": cond, "passed": bool(all(cond.values())), "full_mean_val_mse": float(np.mean(full)),
            "stronger_persistence_val_mse": float(stronger),
            "context_gain_by_seed": {str(s): float(g) for s, g in zip(seeds, gains)},
            "context_gain_mean": float(np.mean(gains)), "context_min_rel_gain": min_gain}


def _paired_interval(err_a: np.ndarray, err_b: np.ndarray, scfg: dict[str, Any]) -> dict[str, float]:
    """Block-bootstrap interval of the mean difference of per-date errors (a minus b)."""
    diff = err_a - err_b
    idx = block_bootstrap_indices(len(diff), scfg["block_length"], scfg["n_boot"], scfg["seed"])
    boot = diff[idx].mean(axis=1)
    return {"difference": float(diff.mean()), "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5))}


def stage_forecast(ctx: Ctx) -> None:
    """Score the references, train the full and twin models, and write the gate record."""
    if ctx.reuse:
        raise GateError("This run reuses frozen forecasters; the forecast stage is not available.")
    _require(ctx, "prepare")
    prep, cfg = ctx.prep, ctx.cfg
    relative = cfg["data"].get("target") == "relative_mean_future_corr"
    refs, choices = reference_forecasts(prep, ctx.proxies, cfg["baselines"], relative)
    rows, preds = [], {}
    for split in ("train", "val"):
        idx = ctx.origins(split)
        for name, pred in refs.items():
            rows.append(_metrics(name, None, split, prep.targets[idx], pred[idx]))
    (ctx.run_dir / "checkpoints").mkdir(exist_ok=True)
    (ctx.run_dir / "predictions").mkdir(exist_ok=True)
    for kind in KINDS:
        for seed in cfg["seeds"]:
            started = time.time()
            ckpt, info = train_forecaster(kind, seed, prep, cfg["forecaster"], 1.0, ctx.device)
            torch.save(ckpt, ctx.ckpt(kind, seed))
            write_json(ctx.ckpt(kind, seed).with_suffix(".json"), {**info, "seconds": time.time() - started})
            model = ctx.model(kind, seed)
            for split in ("train", "val"):
                idx = ctx.origins(split)
                pred = predict(model, prep, idx, ctx.device, 1.0)
                np.save(ctx.run_dir / "predictions" / f"{kind}_seed{seed}__{split}.npy", pred)
                preds[(kind, seed, split)] = pred
                rows.append({**_metrics(kind, seed, split, prep.targets[idx], pred),
                             "epochs_run": info["epochs_run"], "n_params": info["n_params"]})
                if relative and kind == "twin":  # information only, not part of the gate
                    rows.append(_metrics("twin_centred", seed, split, prep.targets[idx],
                                         pred - pred.mean(axis=1, keepdims=True)))
    frame = pd.DataFrame(rows)
    frame.to_csv(ctx.table("forecast_metrics.csv"), index=False)
    val = frame[frame.split == "val"]
    val_mse = {r.model if pd.isna(r.seed) else f"{r.model}|{int(r.seed)}": r.mse for r in val.itertuples()}
    gate = gate_record(val_mse, cfg["seeds"], ctx.primary, cfg["gates"]["context_min_rel_gain"])
    va, y = ctx.origins("val"), prep.targets[ctx.origins("val")]
    per_date = lambda pred: ((y - pred) ** 2).mean(axis=1)
    full = per_date(preds[("itransformer", ctx.primary, "val")])
    paired = {name: _paired_interval(full, per_date(other), cfg["statistics"])
              for name, other in [("twin", preds[("twin", ctx.primary, "val")])]
              + [(n, refs[n][va]) for n in ("persistence_20", "persistence_60", "ewma", "ridge_context")]}
    write_json(ctx.run_dir / "gates.json",
               {"gate": "forecast readiness and context (validation only)", **gate, "val_mse": val_mse,
                "primary_seed": ctx.primary, "baseline_choices": choices,
                "primary_seed_full_minus_other_val_mse": paired,
                "target_val_variance": float(y.var()),
                "note": "Researcher decision required before activation extraction."})
    _mark(ctx, "forecast")
    print(val.to_string(index=False))
    print(f"gate passed: {gate['passed']}  {gate['conditions']}  mean context gain {gate['context_gain_mean']:.3f}")


# --------------------------------------------------------------------------- audit


def error_decomposition(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Split a forecast error into per-industry, per-date, and remaining parts.

    With e = pred - y of shape [T, N]: ``between_industry`` is the mean over
    industries of the squared mean error of the industry, and
    ``within_industry`` is the rest (the two sum to the MSE). Likewise
    ``common_date`` is the mean over dates of the squared cross-sectional mean
    error and ``within_date`` the rest.
    """
    e = pred - y
    mse = float((e ** 2).mean())
    between, common = float((e.mean(axis=0) ** 2).mean()), float((e.mean(axis=1) ** 2).mean())
    yc = y - y.mean(axis=0, keepdims=True)
    pc = pred - pred.mean(axis=0, keepdims=True)
    rho = [spearmanr(pc[:, i], yc[:, i])[0] if pc[:, i].std() > 0 else np.nan for i in range(y.shape[1])]
    return {"mse": mse, "between_industry": between, "within_industry": mse - between,
            "common_date": common, "within_date": mse - common,
            "target_variance": float(y.var()), "target_within_industry_variance": float((yc ** 2).mean()),
            "mean_within_industry_spearman": float(np.nanmean(rho)) if np.isfinite(rho).any() else np.nan}


@torch.no_grad()
def stage_audit(ctx: Ctx) -> None:
    """Source diagnostics before any dictionary is trained.

    Checks the decomposition identities on the frozen checkpoints, measures
    the variance split and self-attention weight of every branch component,
    and scores forecasts with the peer message removed or made uniform.
    """
    _check_forecast_gate(ctx)
    prep = ctx.prep
    var_rows, effect_rows, identity = [], [], {}
    for seed in ctx.cfg["seeds"]:
        model = ctx.model("itransformer", seed)
        before = sha256_file(ctx.ckpt("itransformer", seed))
        x = prep.windows(ctx.origins("val")[:256]).to(ctx.device)
        clean = model(x)
        model.branch_sites = True
        seen: dict[str, torch.Tensor] = {}
        instrumented = model(x, lambda name, h: seen.setdefault(name, h))
        same = model(x, lambda name, h: h.clone() if name.endswith(".peer") else h)
        model.branch_sites = False
        from src.study3.attention_contrast import block_inputs, branches
        br = branches(model.blocks[1].attention, block_inputs(model, x)[1])
        bias = model.blocks[1].attention.out_proj.bias
        identity[str(seed)] = {
            "instrumented_equals_clean_max_abs": float((instrumented - clean).abs().max()),
            "peer_self_replacement_max_abs": float((same - clean).abs().max()),
            "a_equals_own_plus_peer_plus_bias_max_abs":
                float((seen["block2.attention"] - (br.own + br.peer + bias)).abs().max()),
            "peer_mode_clean_max_abs": float((dg.forward_peer_mode(model, x, {}) - clean).abs().max()),
        }
        if max(identity[str(seed)].values()) > 1e-4:
            raise GateError(f"Decomposition identity failed for seed {seed}: {identity[str(seed)]}")
        stats = {s: dg.collect(model, prep.windows(ctx.origins(s)), ctx.device) for s in ("train", "val")}
        var_rows += dg.moment_rows(stats, {"run": ctx.cfg["run_name"], "seed": seed})
        idx = ctx.origins("val")
        y, windows = prep.targets[idx], prep.windows(idx)
        base = predict(model, prep, idx, ctx.device, 1.0)
        base_mse, base_sd = float(((base - y) ** 2).mean()), float(base.std())
        n_blocks = len(model.blocks)
        settings = [({l: mode}, f"block{l}") for l in range(1, n_blocks + 1) for mode in ("zero", "uniform")]
        settings += [({l: mode for l in range(1, n_blocks + 1)}, "all") for mode in ("zero", "uniform")]
        for modes, where in settings:
            pred = torch.cat([dg.forward_peer_mode(model, windows[s:s + 1024].to(ctx.device), modes).cpu()
                              for s in range(0, len(idx), 1024)]).numpy().astype(np.float64)
            mse = float(((pred - y) ** 2).mean())
            effect_rows.append({"seed": seed, "blocks": where, "peer_message": next(iter(modes.values())),
                                "clean_mse": base_mse, "mse": mse, "rel_mse_change": (mse - base_mse) / base_mse,
                                "drift_norm": float(np.sqrt(((pred - base) ** 2).mean()) / base_sd)})
        if sha256_file(ctx.ckpt("itransformer", seed)) != before:
            raise GateError("A forecaster checkpoint changed during the audit.")
    decomposition = []
    idx = ctx.origins("val")
    y = prep.targets[idx]
    refs = {"train_mean": np.broadcast_to(prep.targets[ctx.origins("train")].mean(axis=0), y.shape)}
    for kind in KINDS:
        for seed in ctx.cfg["seeds"]:
            refs[f"{kind}|{seed}"] = predict(ctx.model(kind, seed), prep, idx, ctx.device, 1.0)
    for name, pred in refs.items():
        decomposition.append({"forecast": name, **error_decomposition(y, pred)})
    pd.DataFrame(decomposition).to_csv(ctx.table("forecast_error_decomposition.csv"), index=False)
    write_json(ctx.run_dir / "frozen_inputs.json", {
        "reuse_run": ctx.reuse, "gate_record_sha256": sha256_file(ctx.upstream_dir / "gates.json"),
        "prepared_sha256": sha256_file(ctx.processed / "prepared.npz"),
        "checkpoints_sha256": {f"{k}|{s}": sha256_file(ctx.ckpt(k, s)) for k in KINDS for s in ctx.cfg["seeds"]},
        "n_origins": {s: int(len(ctx.origins(s))) for s in ("train", "val")},
        "last_date_loaded": str(prep.dates[-1]), "relative_c1": ctx.relative_c1,
        "target_row_sum_max_abs": float(np.abs(prep.targets[idx].sum(axis=1)).max())})
    pd.DataFrame(var_rows).to_csv(ctx.table("source_variance.csv"), index=False)
    pd.DataFrame(effect_rows).to_csv(ctx.table("peer_message_effects.csv"), index=False)
    write_json(ctx.run_dir / "identity_checks.json", identity)
    _mark(ctx, "audit")
    frame = pd.DataFrame(var_rows)
    print(frame[(frame.split == "val") & (frame.block == 2)].round(3).to_string(index=False))
    print(pd.DataFrame(effect_rows).round(4).to_string(index=False))


# --------------------------------------------------------------------------- extract and dictionaries


def stage_extract(ctx: Ctx) -> None:
    """Cache training and validation activations at the residual and branch sites."""
    _check_forecast_gate(ctx)
    for kind in KINDS:
        for seed in ctx.cfg["seeds"]:
            model = ctx.model(kind, seed, branch_sites=kind == "itransformer")
            for split in ("train", "val"):
                acts = extract(model, ctx.prep, ctx.origins(split), ctx.sites(kind), ctx.device)
                for site, values in acts.items():
                    path = ctx.act_path(kind, seed, site, split)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, values)
    _mark(ctx, "extract")


def _rows(ctx: Ctx, kind: str, seed: int, site: str, split: str) -> np.ndarray:
    h = ctx.act(kind, seed, site, split)
    return h.reshape(-1, h.shape[-1])


def fidelity_rows(ctx: Ctx, kind: str, seed: int, site: str, split: str) -> list[dict[str, Any]]:
    """Reconstruction and forecast-preservation metrics of the SAE and PCA at one site."""
    prep, idx = ctx.prep, ctx.origins(split)
    model = ctx.model(kind, seed, branch_sites=kind == "itransformer")
    h, y = ctx.act(kind, seed, site, split), prep.targets[idx]
    clean = predict(model, prep, idx, ctx.device, 1.0)
    clean_mse, clean_sd = float(((clean - y) ** 2).mean()), float(clean.std())
    train_mean = _rows(ctx, kind, seed, site, "train").mean(axis=0)
    out = []

    def finish(row: dict[str, Any], h_hat: np.ndarray, replacement) -> None:
        pred = predict(model, prep, idx, ctx.device, 1.0, site_fn=iv.replace_site(site, replacement))
        mse = float(((pred - y) ** 2).mean())
        out.append({"model": kind, "seed": seed, "site": site, "split": split, **row,
                    "recon_r2_vs_train_mean": reconstruction_r2(h, h_hat, train_mean),
                    "clean_mse": clean_mse, "replacement_mse": mse,
                    "rel_mse_degradation": (mse - clean_mse) / clean_mse,
                    "drift_norm": float(np.sqrt(((pred - clean) ** 2).mean()) / clean_sd)})

    sae = load_sae(str(ctx.sae_path(kind, seed, site))).to(ctx.device)
    stats = latent_stats(encode_np(sae, h, ctx.device))
    finish({"method": "sae", "k": sae.k, "mean_l0": stats["mean_l0"], "dead_ratio": stats["dead_ratio"]},
           reconstruct_np(sae, h, ctx.device), lambda t, s=sae: s(t)[0])
    pca = ctx.pca(kind, seed, site)
    for q in ctx.cfg["sae"]["pca_q"]:
        comp = torch.from_numpy(pca.components[:q]).to(ctx.device)
        mean = torch.from_numpy(pca.mean).to(ctx.device)
        finish({"method": "pca", "k": q, "mean_l0": float(q), "dead_ratio": 0.0,
                "explained_share": float(pca.explained[:q].sum() / pca.explained.sum())},
               pca.reconstruct(h, q), lambda t, c=comp, m=mean: (t - m) @ c.T @ c + m)
    return out


def stage_sae(ctx: Ctx) -> None:
    """Train one Top-K SAE and one PCA per source, then measure fidelity (RQ1)."""
    _require(ctx, "extract")
    scfg = ctx.cfg["sae"]
    for kind, seed, site in ctx.cells():
        path = ctx.sae_path(kind, seed, site)
        path.parent.mkdir(parents=True, exist_ok=True)
        train = _rows(ctx, kind, seed, site, "train")
        sae, info = train_sae(train, _rows(ctx, kind, seed, site, "val"), scfg["n_latents"], scfg["k"],
                              scfg, seed, ctx.device)
        save_sae(sae, info, str(path))
        pca = PCA.fit(train)
        np.savez(path.with_name(f"{site}__pca.npz"), mean=pca.mean, components=pca.components,
                 explained=pca.explained)
    rows = []
    for kind, seed, site in ctx.cells():
        for split in ("train", "val"):
            rows += fidelity_rows(ctx, kind, seed, site, split)
    frame = pd.DataFrame(rows)
    frame.to_csv(ctx.table("sae_metrics.csv"), index=False)
    _mark(ctx, "sae")
    print(frame[(frame.split == "val") & (frame.method == "sae")]
          [["model", "seed", "site", "recon_r2_vs_train_mean", "rel_mse_degradation", "drift_norm",
            "dead_ratio"]].round(4).to_string(index=False))


# --------------------------------------------------------------------------- probes


def features(ctx: Ctx, cell: Cell, split: str) -> np.ndarray:
    """Coordinates [T, N, M] of one representation on one split."""
    kind, seed, site, method = cell
    h = ctx.act(kind, seed, site, split)
    if method == "raw":
        return h
    if method == "pca":
        return ctx.pca(kind, seed, site).transform(h).astype(np.float32)
    sae = load_sae(str(ctx.sae_path(kind, seed, site)))
    if method == "sae":
        return encode_np(sae, h, ctx.device)
    if method == "sae_recon":
        return reconstruct_np(sae, h, ctx.device).astype(np.float32)
    if method == "sae_error":
        return (h - reconstruct_np(sae, h, ctx.device)).astype(np.float32)
    raise ValueError(f"Unknown method: {method}")


def _controls(ctx: Ctx, concept: str, idx: np.ndarray, extra: tuple[str, ...] = ()) -> Optional[list[np.ndarray]]:
    if concept in ("TRUE_STATE", "C1_ABS"):
        return [ctx.proxies[c][idx] for c in c3.OWN_HISTORY]
    return c3.controls_for(concept, ctx.proxies, idx, extra)


def per_date_association(values: np.ndarray, proxy: np.ndarray) -> np.ndarray:
    """Spearman correlation across industries on each date; NaN where either side is constant."""
    a = rankdata(values, axis=1)
    b = rankdata(proxy, axis=1)
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(axis=1) / den, np.nan)


def within_date_association(values: np.ndarray, proxy: np.ndarray) -> float:
    """Mean over dates of the cross-sectional Spearman correlation (NaN if never defined)."""
    rho = per_date_association(values, proxy)
    return float(np.nanmean(rho)) if np.isfinite(rho).any() else np.nan


def fit_cell(ctx: Ctx, cell: Cell) -> dict[str, dict[str, Any]]:
    """Fit the training-only readouts of every concept for one representation."""
    rcfg, tr = ctx.cfg["readouts"], ctx.origins("train")
    feats = features(ctx, cell, "train")
    flat = feats.reshape(-1, feats.shape[-1])
    whole_only = cell[3] in ("sae_recon", "sae_error")
    if cell[3] == "sae":
        rate = (flat > 0).mean(axis=0)
        allowed = (rate >= rcfg["min_active"]) & (rate <= rcfg["max_active"])
    else:
        allowed = flat.std(axis=0) > 0
    ks = [] if whole_only else [k for k in rcfg["ks"] if k <= int(allowed.sum())]
    eligible = np.ones(feats.shape[1], dtype=bool)
    cache: dict[Any, np.ndarray] = {}
    out = {}
    for concept in ctx.concepts:
        controls = _controls(ctx, concept, tr)
        proxy = ctx.proxies[concept][tr]
        if controls:
            fit = rd.residual_greedy_readouts(feats, proxy, eligible, controls, ks, rcfg["min_obs"],
                                              None if whole_only else allowed, rcfg["ridge_all"], cache)
        else:
            fit = rd.sparse_readouts(feats, proxy, eligible, None, ks, rcfg["min_obs"],
                                     None if whole_only else allowed, rcfg["ridge_all"], cache)
        fit["n_candidates"] = int(allowed.sum())
        out[concept] = fit
    return out


def score_cell(ctx: Ctx, cell: Cell, fits: dict[str, dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Score the frozen readouts of one representation on one split."""
    idx, rcfg = ctx.origins(split), ctx.cfg["readouts"]
    feats = features(ctx, cell, split)
    eligible = np.ones(feats.shape[1], dtype=bool)
    rows = []
    for concept, fit in fits.items():
        proxy = ctx.proxies[concept][idx]
        controls = _controls(ctx, concept, idx)
        for k, sub in fit["fits"].items():
            values = rd.readout_values(feats, sub)
            plain = rd.score(values, proxy, eligible, rcfg["min_obs"])
            cond = rd.score(values, proxy, eligible, rcfg["min_obs"], controls) if controls else np.nan
            rows.append({
                "model": cell[0], "seed": cell[1], "site": cell[2], "method": cell[3], "concept": concept,
                "k": k, "split": split, "score": cond if controls else plain, "plain_score": plain,
                "conditional_score": cond,
                "c1_adjusted_score": (rd.score(values, proxy, eligible, rcfg["min_obs"],
                                               _controls(ctx, concept, idx, ("C1",)))
                                      if concept == "C2" else np.nan),
                "within_date_score": within_date_association(values, proxy),
                "within_date_undefined_frac": float(np.isnan(per_date_association(values, proxy)).mean()),
                "primary_site": cell[2] == ctx.concept_sites(concept)[0] if concept in c3.CONCEPTS else False,
                "coordinates": " ".join(str(int(j)) for j in sub["cols"]) if k != "all" else "",
            })
    return rows


def probe_cells(ctx: Ctx) -> list[Cell]:
    """Every representation that receives readouts."""
    cells: list[Cell] = []
    for kind, seed, site in ctx.cells():
        cells += [(kind, seed, site, m) for m in ("sae", "pca", "raw")]
        if kind == "itransformer":
            cells += [(kind, seed, site, "sae_recon"), (kind, seed, site, "sae_error")]
    return cells


def load_fits(ctx: Ctx) -> dict[Cell, dict[str, dict[str, Any]]]:
    with open(ctx.run_dir / "selection" / "readouts.pkl", "rb") as handle:
        return pickle.load(handle)


def stage_probes(ctx: Ctx) -> None:
    """Fit concept readouts on training origins and score them on both splits (RQ2)."""
    _require(ctx, "sae")
    fits, rows, selected = {}, [], []
    for cell in probe_cells(ctx):
        fits[cell] = fit_cell(ctx, cell)
        for split in ("train", "val"):
            rows += score_cell(ctx, cell, fits[cell], split)
        if cell[3] in ("sae", "pca"):
            feats = features(ctx, cell, "train")
            flat = feats.reshape(-1, feats.shape[-1])
            explained = ctx.pca(*cell[:3]).explained if cell[3] == "pca" else None
            for concept, fit in fits[cell].items():
                sub = fit["fits"].get(ctx.cfg["readouts"]["k_primary"])
                if sub is None:
                    continue
                for j, coef in zip(sub["cols"], sub["coef"]):
                    selected.append({
                        "model": cell[0], "seed": cell[1], "site": cell[2], "method": cell[3],
                        "concept": concept, "coordinate": int(j), "coefficient": float(coef),
                        "activation_frequency": float((flat[:, j] > 0).mean()) if cell[3] == "sae" else np.nan,
                        "explained_variance_share": (float(explained[j] / explained.sum())
                                                     if explained is not None else np.nan)})
    (ctx.run_dir / "selection").mkdir(exist_ok=True)
    with open(ctx.run_dir / "selection" / "readouts.pkl", "wb") as handle:
        pickle.dump(fits, handle)
    frame = pd.DataFrame(rows)
    frame.to_csv(ctx.table("readout_scores.csv"), index=False)
    pd.DataFrame(selected).to_csv(ctx.table("selected_coordinates.csv"), index=False)
    _mark(ctx, "probes")
    show = frame[(frame.split == "val") & (frame.model == "itransformer") & (frame.seed == ctx.primary)]
    print(show.pivot_table(index=["concept", "site", "method"], columns="k", values="score",
                           aggfunc="first").round(3).to_string())


# --------------------------------------------------------------------------- interventions


def contribution(ctx: Ctx, cell: Cell, cols: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Activation-space contribution of a coordinate subset, in native units.

    For the SAE this is the sum of ``z_j d_j`` over the subset; for PCA the sum
    of centred component scores times their axes.

    Args:
        cell: Representation (method "sae" or "pca").
        cols: Selected coordinate indices.
        h: Site activations of the examples, shape [E, d].

    Returns:
        Contributions of shape [E, d].
    """
    kind, seed, site, method = cell
    if method == "sae":
        sae = load_sae(str(ctx.sae_path(kind, seed, site)))
        z = encode_np(sae, h, ctx.device)[:, cols]
        return z @ sae.W_d[:, cols].cpu().numpy().T
    pca = ctx.pca(kind, seed, site)
    return ((h - pca.mean) @ pca.components[cols].T) @ pca.components[cols]


@torch.inference_mode()
def subset_effects(model, x: torch.Tensor, src: np.ndarray, vectors: np.ndarray, site: str,
                   device: torch.device, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Forecast changes when vectors are added to one token at a site.

    Args:
        model: Frozen forecaster (with branch sites enabled if the site needs them).
        x: Input windows of the examples, shape [E, L, N].
        src: Token index per example, shape [E].
        vectors: Perturbations, shape [E, V, d].
        site: Site name.
        device: Torch device.
        batch: Forward passes per chunk.

    Returns:
        Clean forecasts [E, N] and forecast changes [E, V, N].
    """
    n_ex, n_vec = vectors.shape[:2]
    x_dev = x.to(device)
    clean = torch.cat([model(x_dev[s:s + batch]) for s in range(0, n_ex, batch)])
    src_t = torch.as_tensor(src, device=device)
    vec = torch.as_tensor(vectors, dtype=torch.float32, device=device).reshape(n_ex * n_vec, -1)
    e_idx = torch.arange(n_ex, device=device).repeat_interleave(n_vec)
    out = torch.empty(n_ex * n_vec, clean.shape[1], dtype=torch.float32)
    for start in range(0, len(e_idx), batch):
        e = e_idx[start:start + batch]
        pred = model(x_dev[e], iv.add_at_token(site, src_t[e], vec[start:start + batch]))
        out[start:start + batch] = (pred - clean[e]).cpu()
    return clean.cpu().numpy().astype(np.float64), out.reshape(n_ex, n_vec, -1).numpy().astype(np.float64)


def _date_bootstrap(values: np.ndarray, rows: np.ndarray, n_dates: int, scfg: dict[str, Any]) -> tuple[float, float]:
    """Block-bootstrap interval of a mean over examples, resampling forecast dates."""
    sums = np.bincount(rows, weights=values, minlength=n_dates)
    counts = np.bincount(rows, minlength=n_dates).astype(np.float64)
    idx = block_bootstrap_indices(n_dates, scfg["block_length"], scfg["n_boot"], scfg["seed"])
    boot = sums[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1.0)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def sample_tokens(ctx: Ctx, n_dates: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed uniform sample of (validation date position, industry) pairs, sorted."""
    icfg, n = ctx.cfg["interventions"], len(ctx.prep.industries)
    rng = np.random.default_rng(icfg["sample_seed"])
    flat = np.sort(rng.choice(n_dates * n, size=min(icfg["max_examples"], n_dates * n), replace=False))
    return flat // n, flat % n


def stage_interventions(ctx: Ctx) -> None:
    """Ablate and steer the probed k-coordinate subsets at their own sites (RQ3).

    The examples are a fixed uniform sample of validation tokens, including
    tokens where the subset is inactive (their effect is zero and stays in
    every mean). Controls are random unit directions scaled to the norm of the
    targeted contribution, at the same site and token.
    """
    _require(ctx, "probes")
    icfg, scfg, prep = ctx.cfg["interventions"], ctx.cfg["statistics"], ctx.prep
    fits, k = load_fits(ctx), ctx.cfg["readouts"]["k_primary"]
    idx = ctx.origins("val")
    rows, src = sample_tokens(ctx, len(idx))
    x, y = prep.windows(idx[rows]), prep.targets[idx[rows]]
    d = ctx.cfg["forecaster"]["d_model"]
    rng = np.random.default_rng(icfg["direction_seed"])
    directions = rng.standard_normal((icfg["n_random_directions"], d))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    alphas = [-1.0, 1.0]
    out = []
    mean_err = {seed: (predict(ctx.model("itransformer", seed), prep, idx, ctx.device, 1.0)
                       - prep.targets[idx]).mean(axis=0) for seed in ctx.cfg["seeds"]}
    for seed in ctx.cfg["seeds"]:
        model = ctx.model("itransformer", seed, branch_sites=True)
        for concept in c3.CONCEPTS:
            for site in ctx.concept_sites(concept):
                h = ctx.act("itransformer", seed, site, "val")[rows, src]
                for method in ("sae", "pca"):
                    cell: Cell = ("itransformer", seed, site, method)
                    sub = fits[cell][concept]["fits"].get(k)
                    if sub is None:
                        continue
                    target = contribution(ctx, cell, np.asarray(sub["cols"]), h)       # [E, d]
                    norm = np.linalg.norm(target, axis=1)
                    random = norm[:, None, None] * directions[None]                      # [E, R, d]
                    vectors = np.concatenate([a * np.concatenate([target[:, None], random], axis=1)
                                              for a in alphas], axis=1)                  # [E, A*(1+R), d]
                    clean, delta = subset_effects(model, x, src, vectors, site, ctx.device)
                    delta = delta.reshape(len(src), len(alphas), 1 + len(directions), -1)
                    e = np.arange(len(src))
                    self_delta = delta[e, :, :, src]                                     # [E, A, 1+R]
                    err0 = clean[e, src] - y[e, src]
                    focal_mse = (err0[:, None, None] + self_delta) ** 2 - err0[:, None, None] ** 2
                    # focal change = 2 m d + 2 w d + d^2, with the clean error split into the
                    # industry's mean validation error m and the remainder w
                    m_src = mean_err[seed][src]
                    between_term = 2 * m_src[:, None, None] * self_delta
                    within_term = 2 * (err0 - m_src)[:, None, None] * self_delta
                    all_mse = (((clean - y)[:, None, None, :] + delta) ** 2).mean(-1) \
                        - ((clean - y) ** 2).mean(-1)[:, None, None]
                    all_abs = np.abs(delta).mean(-1)
                    active = norm > 0
                    for ai, alpha in enumerate(alphas):
                        ex_focal = focal_mse[:, ai, 0] - focal_mse[:, ai, 1:].mean(1)
                        ex_abs = all_abs[:, ai, 0] - all_abs[:, ai, 1:].mean(1)
                        lo_f, hi_f = _date_bootstrap(ex_focal, rows, len(idx), scfg)
                        lo_a, hi_a = _date_bootstrap(ex_abs, rows, len(idx), scfg)
                        out.append({
                            "seed": seed, "concept": concept, "site": site, "method": method,
                            "alpha": alpha, "coordinates": " ".join(str(int(j)) for j in sub["cols"]),
                            "n_examples": len(src), "coverage": float(active.mean()),
                            "mean_norm": float(norm.mean()),
                            "clean_focal_mse": float((err0 ** 2).mean()),
                            "targeted_all_abs": float(all_abs[:, ai, 0].mean()),
                            "random_all_abs": float(all_abs[:, ai, 1:].mean()),
                            "excess_all_abs": float(ex_abs.mean()), "excess_all_abs_lo": lo_a,
                            "excess_all_abs_hi": hi_a,
                            "targeted_self_abs": float(np.abs(self_delta[:, ai, 0]).mean()),
                            "random_self_abs": float(np.abs(self_delta[:, ai, 1:]).mean()),
                            "targeted_self_signed": float(self_delta[:, ai, 0].mean()),
                            "targeted_focal_mse_change": float(focal_mse[:, ai, 0].mean()),
                            "random_focal_mse_change": float(focal_mse[:, ai, 1:].mean()),
                            "excess_focal_mse_change": float(ex_focal.mean()),
                            "excess_focal_mse_lo": lo_f, "excess_focal_mse_hi": hi_f,
                            "excess_focal_mse_rel": float(ex_focal.mean() / (err0 ** 2).mean()),
                            "excess_between_industry_term": float(
                                (between_term[:, ai, 0] - between_term[:, ai, 1:].mean(1)).mean()),
                            "excess_within_industry_term": float(
                                (within_term[:, ai, 0] - within_term[:, ai, 1:].mean(1)).mean()),
                            "excess_quadratic_term": float(
                                (self_delta[:, ai, 0] ** 2 - (self_delta[:, ai, 1:] ** 2).mean(1)).mean()),
                            "targeted_all_mse_change": float(all_mse[:, ai, 0].mean()),
                            "random_all_mse_change": float(all_mse[:, ai, 1:].mean()),
                            "active_only_excess_focal_mse": (float(ex_focal[active].mean())
                                                             if active.any() else np.nan),
                        })
    frame = pd.DataFrame(out)
    frame.to_csv(ctx.table("intervention_scores.csv"), index=False)
    _mark(ctx, "interventions")
    print(frame[(frame.seed == ctx.primary) & (frame.alpha == -1.0)]
          [["concept", "site", "method", "coverage", "targeted_all_abs", "random_all_abs",
            "excess_focal_mse_rel", "excess_focal_mse_lo", "excess_focal_mse_hi"]].round(5).to_string(index=False))


# --------------------------------------------------------------------------- peer-only sensitivity


@torch.no_grad()
def stage_sensitivity(ctx: Ctx) -> None:
    """Secondary check: shift the peers in time while the focal history is fixed.

    For each sampled validation token, every other industry's 60-day input is
    rolled by a fixed number of days (the focal series is untouched, peer
    marginals and peer-to-peer alignment are preserved, focal-to-peer
    alignment is broken). Reported: the change of the C1 proxy computed from
    the window, of the frozen C1 readouts, and of the focal forecast in the
    full model and in the twin (which must not move). This is an input
    sensitivity test, not a market intervention.
    """
    _require(ctx, "probes")
    icfg, prep = ctx.cfg["interventions"], ctx.prep
    fits, k = load_fits(ctx), ctx.cfg["readouts"]["k_primary"]
    idx = ctx.origins("val")
    rows, src = sample_tokens(ctx, len(idx))
    rows, src = rows[:icfg["sensitivity_examples"]], src[:icfg["sensitivity_examples"]]
    x = prep.windows(idx[rows])
    e = np.arange(len(src))
    shifted = torch.roll(x, icfg["peer_shift_days"], dims=1)
    e_t, src_t = torch.as_tensor(e), torch.as_tensor(src)
    shifted[e_t, :, src_t] = x[e_t, :, src_t]
    def window_proxies(w: torch.Tensor) -> dict[str, np.ndarray]:
        c1, c2 = np.empty(len(src)), np.empty(len(src))
        for j in range(len(src)):
            mean, sd = row_stats(window_corr(w[j].numpy().astype(np.float64)))
            c1[j] = mean[src[j]] - (mean.mean() if ctx.relative_c1 else 0.0)
            c2[j] = sd[src[j]]
        return {"C1": c1, "C2": c2}

    before, after = window_proxies(x), window_proxies(shifted)
    out = []
    for seed in ctx.cfg["seeds"]:
        full, twin = ctx.model("itransformer", seed, branch_sites=True), ctx.model("twin", seed)
        captured: dict[str, torch.Tensor] = {}

        def run(inp: torch.Tensor) -> tuple[np.ndarray, dict[str, np.ndarray]]:
            captured.clear()
            pred = full(inp.to(ctx.device), lambda name, h: captured.setdefault(name, h))
            return pred.cpu().numpy()[e, src], {s: captured[s].cpu().numpy()[e, src] for s in ctx.concept_sites("C1")}

        pred0, act0 = run(x)
        pred1, act1 = run(shifted)
        twin_move = (twin(shifted.to(ctx.device)) - twin(x.to(ctx.device))).cpu().numpy()[e, src]
        for concept, site, method in [(c, s, m) for c in c3.CROSS_VARIABLE
                                      for s in ctx.concept_sites("C1") for m in ("sae", "pca")]:
                d_proxy = after[concept] - before[concept]
                base = {"seed": seed, "concept": concept, "n_examples": len(src),
                        "peer_shift_days": icfg["peer_shift_days"],
                        "mean_proxy_change": float(d_proxy.mean()),
                        "full_focal_forecast_change": float((pred1 - pred0).mean()),
                        "full_focal_forecast_abs_change": float(np.abs(pred1 - pred0).mean()),
                        "forecast_vs_proxy_change_spearman": float(spearmanr(pred1 - pred0, d_proxy)[0]),
                        "twin_focal_max_abs_change": float(np.abs(twin_move).max())}
                cell: Cell = ("itransformer", seed, site, method)
                sub = fits[cell][concept]["fits"].get(k)
                if sub is None:
                    continue

                def readout(h: np.ndarray) -> np.ndarray:
                    if method == "sae":
                        z = encode_np(load_sae(str(ctx.sae_path(*cell[:3]))), h, ctx.device)
                    else:
                        z = ctx.pca(*cell[:3]).transform(h)
                    return rd.apply_linear(z[:, sub["cols"]], sub)

                change = readout(act1[site]) - readout(act0[site])
                out.append({**base, "site": site, "method": method,
                            "mean_readout_change": float(change.mean()),
                            "readout_vs_proxy_change_spearman": float(spearmanr(change, d_proxy)[0]),
                            "share_same_sign": float((np.sign(change) == np.sign(d_proxy)).mean())})
    frame = pd.DataFrame(out)
    frame.to_csv(ctx.table("peer_shift_sensitivity.csv"), index=False)
    _mark(ctx, "sensitivity")
    print(frame.round(4).to_string(index=False))


# --------------------------------------------------------------------------- inference


def _stat(values: np.ndarray, proxy: np.ndarray, controls: Optional[list[np.ndarray]], min_obs: int):
    eligible = np.ones(values.shape[1], dtype=bool)
    if controls:
        return rd.partial_stat(values, proxy, controls, eligible, min_obs)
    return lambda idx: association(values[idx], proxy[idx], eligible, min_obs)[0]


def stage_inference(ctx: Ctx) -> None:
    """Descriptive block-bootstrap intervals for the k-coordinate scores and paired contrasts.

    Primary seed, validation origins, frozen readouts. Evaluation ranks and
    nuisance fits are recomputed in every resample; nothing is refitted. No
    p-values are produced: all Study 3 development comparisons are descriptive.
    """
    _require(ctx, "probes")
    scfg, rcfg = ctx.cfg["statistics"], ctx.cfg["readouts"]
    fits, k, seed = load_fits(ctx), rcfg["k_primary"], ctx.primary
    idx = ctx.origins("val")
    cache: dict[Cell, np.ndarray] = {}

    def values(cell: Cell, concept: str) -> Optional[np.ndarray]:
        sub = fits[cell][concept]["fits"].get(k)
        if sub is None:
            return None
        if cell not in cache:
            cache[cell] = features(ctx, cell, "val")
        return rd.readout_values(cache[cell], sub)

    plan = []  # (label, concept, cell a, cell b or None)
    for concept in ctx.concepts:
        sites = ctx.concept_sites(concept if concept in c3.CONCEPTS else "C1")
        for site in sites:
            sae, pca = ("itransformer", seed, site, "sae"), ("itransformer", seed, site, "pca")
            plan += [("sae", concept, sae, None), ("pca", concept, pca, None),
                     ("sae_minus_pca", concept, sae, pca)]
        if concept not in c3.OWN_HISTORY:
            res, att, peer = (("itransformer", seed, s, "sae") for s in
                              (sites[0], "block2.attention", "block2.peer"))
            plan += [("peer_sae_minus_attention_sae", concept, peer, att),
                     ("peer_sae_minus_residual_sae", concept, peer, res),
                     ("attention_sae_minus_residual_sae", concept, att, res),
                     ("full_minus_twin_residual_sae", concept, res, ("twin", seed, sites[0], "sae"))]
    rows = []
    for block in [scfg["block_length"]] + scfg["sensitivity_block_lengths"]:
        boot_idx = block_bootstrap_indices(len(idx), block, scfg["n_boot"], scfg["seed"])
        memo: dict[tuple[Cell, str], tuple[float, np.ndarray]] = {}

        def evaluate(cell: Cell, concept: str) -> Optional[tuple[float, np.ndarray]]:
            if (cell, concept) not in memo:
                v = values(cell, concept)
                if v is None:
                    return None
                stat = _stat(v, ctx.proxies[concept][idx], _controls(ctx, concept, idx), rcfg["min_obs"])
                obs = float(stat(np.arange(len(idx))[None, :])[0])
                boot = np.concatenate([stat(boot_idx[s:s + 100]) for s in range(0, len(boot_idx), 100)])
                memo[(cell, concept)] = (obs, boot)
            return memo[(cell, concept)]

        cross: dict[tuple[Cell, str], Optional[tuple[float, np.ndarray]]] = {}

        def evaluate_cross(cell: Cell, concept: str) -> Optional[tuple[float, np.ndarray]]:
            """Mean per-date cross-sectional association; dates are resampled, nothing refitted."""
            if (cell, concept) not in cross:
                v = values(cell, concept)
                rho = None if v is None else per_date_association(v, ctx.proxies[concept][idx])
                cross[(cell, concept)] = None if rho is None or not np.isfinite(rho).any() else (
                    float(np.nanmean(rho)), np.nanmean(rho[boot_idx], axis=1))
            return cross[(cell, concept)]

        for metric, fn in (("within_industry", evaluate), ("within_date", evaluate_cross)):
          for label, concept, a, b in plan:
            if metric == "within_date" and concept in c3.OWN_HISTORY + ["TRUE_STATE"]:
                continue
            ra, rb = fn(a, concept), (fn(b, concept) if b else None)
            if ra is None or (b and rb is None):
                continue
            obs = ra[0] - (rb[0] if rb else 0.0)
            boot = ra[1] - (rb[1] if rb else 0.0)
            rows.append({"metric": metric, "block_length": block, "estimand": label, "concept": concept, "site": a[2],
                         "estimate": obs, "ci_low": float(np.percentile(boot, 2.5)),
                         "ci_high": float(np.percentile(boot, 97.5)),
                         "basic_ci_low": float(2 * obs - np.percentile(boot, 97.5)),
                         "basic_ci_high": float(2 * obs - np.percentile(boot, 2.5)),
                         "first": ra[0], "second": rb[0] if rb else np.nan, "seed": seed, "k": k})
    frame = pd.DataFrame(rows)
    frame.to_csv(ctx.table("inference.csv"), index=False)
    _mark(ctx, "inference")
    print(frame[frame.block_length == scfg["block_length"]].round(3).to_string(index=False))


# --------------------------------------------------------------------------- entry point

STAGES = {"prepare": stage_prepare, "forecast": stage_forecast, "audit": stage_audit,
          "extract": stage_extract, "sae": stage_sae, "probes": stage_probes,
          "interventions": stage_interventions, "sensitivity": stage_sensitivity,
          "inference": stage_inference}


def main() -> None:
    """Parse arguments and run one stage."""
    parser = argparse.ArgumentParser(description="Study 3 development pipeline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=list(STAGES) + ["approve"])
    parser.add_argument("--approved-by", default=None)
    args = parser.parse_args()
    ctx = Ctx(load_study_config(args.config))
    set_seed(ctx.primary)
    if args.stage == "approve":
        if not args.approved_by:
            raise SystemExit("--approved-by is required.")
        stage_approve(ctx, args.approved_by)
        return
    started = time.time()
    STAGES[args.stage](ctx)
    print(f"stage {args.stage} of {ctx.cfg['run_name']} finished in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
