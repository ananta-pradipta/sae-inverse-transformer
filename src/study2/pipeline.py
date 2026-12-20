"""Staged pipeline of the redesigned study (preregistration/protocol_v2.md).

Usage:
    python -m src.study2.pipeline --config configs/study2.yaml --stage <stage>

Stages: prepare, forecast, extract, sae, centred, select, diagnostics, test, report, approve, smoke.
A configuration with ``reuse_run`` (amendment B3) reuses the frozen models,
activations, and autoencoders of that earlier run and repeats only the stages
from ``centred`` and ``select`` onward in its own output directory.
Gates (protocol, forecast, manifest) are recorded in
``preregistration/approvals_v2.json`` and are approved only on the
researcher's explicit instruction. Runs with ``secondary: true`` (fold
replications, simulated positive control) require the protocol approval only;
runs with ``smoke: true`` bypass every gate and are never evidence.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import itertools
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from src import data as data_mod
from src import interventions as iv
from src.extract_activations import extract
from src.models.itransformer import build_forecaster
from src.models.representation_baselines import PCA, reconstruction_r2
from src.models.sae import TopKSAE
from src.store import Store
from src.study2 import concepts as c2
from src.train_forecaster import load_forecaster, predict, train_forecaster
from src.train_sae import encode_np, latent_stats, load_sae, reconstruct_np, save_sae, train_sae
from src.utils import (env_info, get_device, load_config, read_json, set_seed, sha256_file,
                       sha256_obj, utc_now, write_json)

PREREG = Path("preregistration")
APPROVALS = PREREG / "approvals_v2.json"
TRAINED_KINDS = ["itransformer", "twin"]
UPSTREAM_STAGES = ("prepare", "forecast", "extract", "sae")
# Keys that a run with ``reuse_run`` may change without invalidating the reused artefacts.
ANALYSIS_ONLY_KEYS = ("run_name", "reuse_run", "independent_run", "b4")
ANALYSIS_ONLY_READOUT_KEYS = ("conditional_fit", "reconstruction_probes")


class GateError(RuntimeError):
    """Raised when a stage is requested before its approval gate is satisfied."""


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_study_config(path: str | Path) -> dict[str, Any]:
    """Load a configuration; a ``base`` key names a file whose values are inherited."""
    cfg = load_config(path)
    if "base" in cfg:
        base = load_study_config(Path(path).parent / cfg.pop("base"))
        cfg = _merge(base, cfg)
    return cfg


class Ctx:
    """Run context: configuration, artifact store, device, and lazily loaded data."""

    def __init__(self, cfg: dict[str, Any], config_path: str | Path = "", unlocked: bool = False) -> None:
        self.cfg = cfg
        self.config_path = Path(config_path) if config_path else None
        self.groups = load_config(cfg["groups_file"])
        self.run_dir = Path("outputs") / cfg["run_name"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.processed = Path(cfg["data"]["processed_dir"])
        self.reuse = cfg.get("reuse_run")
        self.artefact_dir = Path("outputs") / self.reuse if self.reuse else self.run_dir
        self.store = Store(self.run_dir, self.processed, unlocked=unlocked, artefact_dir=self.artefact_dir)
        self.device = get_device(cfg.get("device", "auto"))
        self.smoke = bool(cfg.get("smoke", False))
        self.secondary = bool(cfg.get("secondary", False))
        self.scale = float(cfg["data"].get("target_scale", 1.0))
        self.primary = cfg["primary_seed"]
        self._prep = None
        self._proxies = None

    @property
    def prep(self) -> data_mod.Prepared:
        if self._prep is None:
            self._prep = data_mod.load_prepared(self.processed)
        return self._prep

    @property
    def proxies(self) -> dict[str, np.ndarray]:
        if self._proxies is None:
            z = np.load(self.processed / "concepts.npz")
            self._proxies = {name: z[name] for name in z.files}
        return self._proxies

    @property
    def group_ids(self) -> np.ndarray:
        return c2.group_index(self.prep.industries, self.groups)

    @property
    def k_star(self) -> int:
        return int(read_json(self.artefact_dir / "k_choice.json")["k"])

    def model(self, kind: str, seed: int):
        """Load a frozen model; "masked" is the full model with the self-only mask at inference."""
        source = "itransformer" if kind == "masked" else kind
        model = load_forecaster(str(self.store.ckpt(source, seed)), self.device)[0]
        if kind == "masked":
            model.self_only = True
        return model

    def origins(self, split: str) -> np.ndarray:
        return self.store.origins(self.prep, split)


# --------------------------------------------------------------------------- markers and gates


def _mark(ctx: Ctx, stage: str, extra: dict[str, Any] | None = None) -> None:
    write_json(ctx.run_dir / "_stages" / f"{stage}.json",
               {"utc": utc_now(), "git_commit": env_info()["git_commit"],
                "config_sha256": sha256_obj(ctx.cfg), **(extra or {})})
    with open(ctx.run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(ctx.cfg, handle, sort_keys=False)


def upstream_view(cfg: dict[str, Any]) -> dict[str, Any]:
    """The configuration without the keys that only affect the analysis stages."""
    out = copy.deepcopy(cfg)
    for key in ANALYSIS_ONLY_KEYS:
        out.pop(key, None)
    for key in ANALYSIS_ONLY_READOUT_KEYS:
        out.get("readouts", {}).pop(key, None)
    return out


def _require(ctx: Ctx, stage: str) -> None:
    if ctx.reuse and stage in UPSTREAM_STAGES:
        marker = ctx.artefact_dir / "_stages" / f"{stage}.json"
        source_cfg_path = ctx.artefact_dir / "config.yaml"
        if not marker.exists() or not source_cfg_path.exists():
            raise GateError(f"Stage '{stage}' has not completed for the reused run '{ctx.reuse}'.")
        with open(source_cfg_path, encoding="utf-8") as handle:
            source_cfg = yaml.safe_load(handle)
        if read_json(marker)["config_sha256"] != sha256_obj(source_cfg):
            raise GateError(f"The configuration of the reused run '{ctx.reuse}' changed after stage '{stage}'.")
        if upstream_view(ctx.cfg) != upstream_view(source_cfg):
            raise GateError(f"Run '{ctx.cfg['run_name']}' differs from the reused run '{ctx.reuse}' in more "
                            f"than the analysis-only settings; its models cannot be reused.")
        return
    marker = ctx.run_dir / "_stages" / f"{stage}.json"
    if not marker.exists():
        raise GateError(f"Stage '{stage}' has not completed for run '{ctx.cfg['run_name']}'.")
    if read_json(marker)["config_sha256"] != sha256_obj(ctx.cfg):
        raise GateError(f"The configuration changed after stage '{stage}'; rerun it.")


def _approvals() -> list[dict[str, Any]]:
    return read_json(APPROVALS) if APPROVALS.exists() else []


def gate_target(ctx: Ctx, gate: str) -> Path:
    """File whose hash is approved for a gate."""
    return {"protocol": Path(ctx.cfg["protocol_file"]),
            "forecast": ctx.run_dir / "gates.json",
            "manifest": ctx.store.selection_dir() / "manifest.json"}[gate]


def bound_files(ctx: Ctx) -> dict[str, str]:
    """Hashes of the configuration (with its inheritance chain), grouping, and raw data files."""
    paths = [Path(ctx.cfg["groups_file"])]
    current = ctx.config_path
    while current is not None:  # the configuration and every file it inherits from
        paths.append(current)
        base = load_config(current).get("base")
        current = current.parent / base if base else None
    data_cfg = ctx.cfg["data"]
    if data_cfg["source"] == "french49":
        paths.append(Path(data_cfg["raw_dir"]) / data_cfg["url"].rsplit("/", 1)[-1])
    return {str(p): sha256_file(p) for p in paths if p.exists()}


def tracked_code_dirty(ctx: Ctx) -> bool | None:
    """Whether src/, configs/, or the protocol differ from the last commit (None outside Git)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs",
                              ctx.cfg["protocol_file"]], capture_output=True, text=True, check=True)
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def stage_approve(ctx: Ctx, gate: str, approved_by: str) -> None:
    """Record a researcher approval. Run only on the researcher's explicit instruction."""
    target = gate_target(ctx, gate)
    if not target.exists():
        raise GateError(f"Nothing to approve: {target} does not exist.")
    if not ctx.smoke and tracked_code_dirty(ctx):
        raise GateError("Uncommitted changes in src/, configs/, or the protocol. Commit first so "
                        "the approval records an exact implementation state.")
    sha = sha256_file(target)
    record = {"gate": gate, "sha256": sha, "file": str(target), "approved_by": approved_by,
              "approved_utc": utc_now(), "git_commit": env_info()["git_commit"],
              "run_name": ctx.cfg["run_name"], "bound_files": bound_files(ctx)}
    write_json(APPROVALS, _approvals() + [record])
    print(f"Recorded approval of gate '{gate}' ({sha[:12]}) by {approved_by}.")


def _check_gate(ctx: Ctx, gate: str) -> None:
    if ctx.smoke:
        return
    if ctx.secondary and gate != "protocol":
        return
    target = gate_target(ctx, gate)
    hint = (f"The researcher must review it; then record approval with --stage approve "
            f"--gate {gate} --approved-by NAME.")
    if not target.exists():
        raise GateError(f"Gate '{gate}': {target} does not exist. {hint}")
    sha = sha256_file(target)
    records = [a for a in _approvals() if a["gate"] == gate and a["sha256"] == sha]
    if not records:
        raise GateError(f"Gate '{gate}' is not approved for the current {target}. {hint}")
    if ctx.secondary:
        return  # secondary runs share the protocol approval of the main configuration
    current = bound_files(ctx)
    bound = records[-1].get("bound_files", {})
    changed = sorted(p for p in set(bound) | set(current) if bound.get(p) != current.get(p))
    if changed:
        raise GateError(f"Gate '{gate}': files changed since approval: {changed}. Record the "
                        f"change in preregistration/amendments.md and obtain a new approval.")


# --------------------------------------------------------------------------- prepare


def stage_prepare(ctx: Ctx) -> None:
    """Build the dataset, the relative-volatility targets, and the concept proxies."""
    audit = data_mod.prepare(ctx.cfg["data"], ctx.groups, ctx.processed)
    prep = ctx.prep
    proxies = c2.compute_proxies(prep.returns, prep.industries, ctx.groups, ctx.cfg["concepts"])
    raw = np.load(ctx.processed / "prepared.npz")
    if "common_factor" in raw.files:  # simulated positive control: the true latent state
        proxies["TRUE_FACTOR"] = np.repeat(raw["common_factor"][:, None], prep.returns.shape[1], axis=1)
    np.savez_compressed(ctx.processed / "concepts.npz", **proxies)
    coverage = []
    for split in ("train", "val", "test"):
        idx = prep.origins[split]
        for name, values in proxies.items():
            elig = c2.eligible_mask(name, ctx.group_ids)
            coverage.append({"split": split, "proxy": name, "n_origins": len(idx),
                             "defined_frac": float(np.isfinite(values[idx][:, elig]).mean()) if len(idx) else np.nan})
    pd.DataFrame(coverage).to_csv(ctx.store.table("proxy_coverage.csv"), index=False)
    pd.DataFrame(audit["splits"]).to_csv(ctx.store.table("data_audit.csv"), index=False)
    _mark(ctx, "prepare")
    print(pd.DataFrame(audit["splits"]).to_string(index=False))


# --------------------------------------------------------------------------- forecast


def _metrics(name: str, seed: Any, split: str, y: np.ndarray, yhat: np.ndarray,
             y_persist: np.ndarray) -> dict[str, Any]:
    err, ref = (y - yhat) ** 2, (y - y_persist) ** 2
    return {"model": name, "seed": seed, "split": split, "mse": float(err.mean()),
            "mae": float(np.abs(y - yhat).mean()),
            "r2_vs_zero": float(1 - err.sum() / (y ** 2).sum()),
            "r2_vs_persistence": float(1 - err.sum() / ref.sum()), "n_origins": int(y.shape[0])}


def linear_baselines(ctx: Ctx) -> dict[str, np.ndarray]:
    """Own-history and context-aware pooled linear forecasts for every date, fitted on train."""
    prep, cfg = ctx.prep, ctx.cfg
    eps = cfg["concepts"]["log_eps"]
    own = [c2.own_log_vol(prep.returns, w, eps) for w in cfg["baselines"]["windows"]]
    ctxt = [np.repeat(v.mean(axis=1, keepdims=True), v.shape[1], axis=1) for v in own]
    tr = prep.origins["train"]
    out = {}
    for name, feats in (("linear_own", own), ("linear_context", own + ctxt)):
        design = np.stack(feats + [np.ones_like(own[0])], axis=-1)
        x, y = design[tr].reshape(-1, design.shape[-1]), prep.targets[tr].reshape(-1)
        ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
        coef = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
        out[name] = design @ coef
    return out


def _train_setting(ctx: Ctx, fcfg: dict[str, Any], seeds: list[int]) -> dict[tuple[str, int], tuple[dict, dict]]:
    return {(kind, seed): train_forecaster(kind, seed, ctx.prep, fcfg, ctx.scale, ctx.device)
            for kind in TRAINED_KINDS for seed in seeds}


def _gate_summary(ctx: Ctx, runs: dict[tuple[str, int], tuple[dict, dict]], persist_val_mse: float) -> dict[str, Any]:
    val = {key: (info["best_val_rmse_scaled"] / ctx.scale) ** 2 for key, (_, info) in runs.items()}
    seeds = sorted({s for _, s in runs})
    gains = [1 - val[("itransformer", s)] / val[("twin", s)] for s in seeds]
    return {"val_mse": {f"{k}|{s}": v for (k, s), v in val.items()},
            "readiness_passed": bool(val[("itransformer", ctx.primary)] < persist_val_mse),
            "context_gain_by_seed": dict(zip(map(str, seeds), gains)),
            "context_gain_mean": float(np.mean(gains)),
            "context_passed": bool(all(g > 0 for g in gains)
                                   and np.mean(gains) >= ctx.cfg["gates"]["context_min_rel_gain"])}


def stage_forecast(ctx: Ctx) -> None:
    """Train the full and twin models, score baselines, and write the gate record."""
    _require(ctx, "prepare")
    _check_gate(ctx, "protocol")
    prep, cfg = ctx.prep, ctx.cfg
    fcfg = dict(cfg["forecaster"])
    base = {"zero": np.zeros_like(prep.targets), "persistence": ctx.proxies["E_REL_VOL"],
            **linear_baselines(ctx)}
    va = prep.origins["val"]
    persist_val = float(((prep.targets[va] - base["persistence"][va]) ** 2).mean())
    runs = _train_setting(ctx, fcfg, cfg["seeds"])
    gate = _gate_summary(ctx, runs, persist_val)
    tuning_used, tried = False, []
    if not (gate["readiness_passed"] and gate["context_passed"]) and not ctx.smoke:
        tuning_used = True
        grid = fcfg["tuning_grid"]
        best = (gate["val_mse"][f"itransformer|{ctx.primary}"], fcfg, runs, gate)
        for lr, dropout, wd in itertools.product(grid["lr"], grid["dropout"], grid["weight_decay"]):
            trial = {**fcfg, "lr": lr, "dropout": dropout, "weight_decay": wd}
            if (lr, dropout, wd) == (fcfg["lr"], fcfg["dropout"], fcfg["weight_decay"]):
                continue
            trial_runs = _train_setting(ctx, trial, cfg["seeds"])
            trial_gate = _gate_summary(ctx, trial_runs, persist_val)
            score = trial_gate["val_mse"][f"itransformer|{ctx.primary}"]
            tried.append({"lr": lr, "dropout": dropout, "weight_decay": wd, "primary_val_mse": score})
            if score < best[0]:
                best = (score, trial, trial_runs, trial_gate)
        _, fcfg, runs, gate = best
    rows = []
    for split in ("train", "val"):
        idx = prep.origins[split]
        for name, pred in base.items():
            rows.append(_metrics(name, None, split, prep.targets[idx], pred[idx], base["persistence"][idx]))
    (ctx.run_dir / "predictions").mkdir(exist_ok=True)
    (ctx.run_dir / "checkpoints").mkdir(exist_ok=True)
    for (kind, seed), (ckpt, info) in runs.items():
        torch.save(ckpt, ctx.store.ckpt(kind, seed))
        write_json(ctx.store.ckpt(kind, seed).with_suffix(".json"), info)
        model = ctx.model(kind, seed)
        for split in ("train", "val"):
            idx = prep.origins[split]
            pred = predict(model, prep, idx, ctx.device, ctx.scale)
            np.save(ctx.run_dir / "predictions" / f"{kind}_seed{seed}__{split}.npy", pred)
            rows.append({**_metrics(kind, seed, split, prep.targets[idx], pred, base["persistence"][idx]),
                         "epochs_run": info["epochs_run"], "n_params": info["n_params"]})
    set_seed(ctx.primary)
    blank = build_forecaster("itransformer", prep.lookback, fcfg)
    torch.save({"state_dict": blank.state_dict(), "kind": "itransformer", "seed": ctx.primary,
                "model_cfg": {**{k: fcfg[k] for k in ("d_model", "n_blocks", "n_heads", "d_ff", "dropout")},
                              "head": fcfg.get("head", "softplus")},
                "lookback": prep.lookback, "scale": ctx.scale}, ctx.store.ckpt("untrained", ctx.primary))
    pd.DataFrame(rows).to_csv(ctx.store.table("forecast_metrics.csv"), index=False)
    record = {"gate": "readiness and context (validation only)", **gate,
              "persistence_val_mse": persist_val, "primary_seed": ctx.primary,
              "context_min_rel_gain": cfg["gates"]["context_min_rel_gain"],
              "tuning_grid_used": tuning_used, "tuning_trials": tried,
              "chosen_hyperparameters": {k: fcfg[k] for k in ("lr", "dropout", "weight_decay")},
              "baseline_val_mse": {n: float(((prep.targets[va] - p[va]) ** 2).mean()) for n, p in base.items()},
              "note": "Researcher decision required before activation extraction."}
    write_json(ctx.run_dir / "gates.json", record)
    _mark(ctx, "forecast")
    print(pd.DataFrame(rows).query("split == 'val'").to_string(index=False))
    print(f"readiness passed: {gate['readiness_passed']}; context passed: {gate['context_passed']} "
          f"(mean gain {gate['context_gain_mean']:.3f})")


# --------------------------------------------------------------------------- centred baseline


def stage_centred(ctx: Ctx) -> None:
    """Secondary baseline of amendment B3: independent forecasts, centred afterwards.

    A self-only network (the twin architecture) is trained on each industry's
    absolute 20-day log volatility, so no information about other industries
    enters it. Its forecasts are then centred across industries. The same is
    done with the pooled own-history linear model. This measures how much of
    the context gain is the arithmetic of subtracting the cross-sectional mean.
    """
    _require(ctx, "forecast")
    if ctx.cfg.get("independent_run"):
        raise GateError("This run uses the frozen independent baseline of "
                        f"'{ctx.cfg['independent_run']}'; it is not retrained.")
    prep, cfg = ctx.prep, ctx.cfg
    eps = cfg["concepts"]["log_eps"]
    log_vol = np.log(data_mod.compute_targets(prep.returns, prep.horizon) + eps)
    tr = prep.origins["train"]
    offset = float(log_vol[tr].mean())
    chosen = read_json(ctx.artefact_dir / "gates.json")["chosen_hyperparameters"]
    fcfg = {**cfg["forecaster"], **chosen}
    absolute = dataclasses.replace(prep, targets=log_vol - offset)
    own = [c2.own_log_vol(prep.returns, w, eps) for w in cfg["baselines"]["windows"]]
    design = np.stack(own + [np.ones_like(own[0])], axis=-1)
    x, y = design[tr].reshape(-1, design.shape[-1]), log_vol[tr].reshape(-1)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    linear = design @ np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
    (ctx.run_dir / "checkpoints").mkdir(exist_ok=True)
    rows = []
    for split in ("train", "val"):
        idx = prep.origins[split]
        pred = linear[idx] - linear[idx].mean(axis=1, keepdims=True)
        rows.append(_metrics("linear_own_centred", None, split, prep.targets[idx], pred,
                             ctx.proxies["E_REL_VOL"][idx]))
    for seed in cfg["seeds"]:
        ckpt, info = train_forecaster("twin", seed, absolute, fcfg, ctx.scale, ctx.device)
        path = centred_ckpt(ctx, seed)
        torch.save(ckpt, path)
        write_json(path.with_suffix(".json"), {**info, "target_offset": offset})
        for split in ("train", "val"):
            idx = prep.origins[split]
            rows.append({**_metrics("independent_centred", seed, split, prep.targets[idx],
                                    centred_forecast(ctx, seed, idx), ctx.proxies["E_REL_VOL"][idx]),
                         "epochs_run": info["epochs_run"], "n_params": info["n_params"]})
    pd.DataFrame(rows).to_csv(ctx.store.table("centred_baseline.csv"), index=False)
    _mark(ctx, "centred")
    print(pd.DataFrame(rows).query("split == 'val'").to_string(index=False))


def centred_ckpt(ctx: Ctx, seed: int) -> Path:
    """Checkpoint path of the independent absolute-volatility network.

    It lies in the run's own directory, or in that of the run named by
    ``independent_run`` (amendment B4: the frozen baseline of an earlier run).
    """
    owner = ctx.cfg.get("independent_run")
    root = Path("outputs") / owner if owner else ctx.run_dir
    return root / "checkpoints" / f"forecaster_independent_seed{seed}.pt"


def centred_forecast(ctx: Ctx, seed: int, idx: np.ndarray) -> np.ndarray:
    """Forecasts of the independent network, centred across industries on every date."""
    model = load_forecaster(str(centred_ckpt(ctx, seed)), ctx.device)[0]
    pred = predict(model, ctx.prep, idx, ctx.device, ctx.scale)
    return pred - pred.mean(axis=1, keepdims=True)


# --------------------------------------------------------------------------- extract


def activation_plan(ctx: Ctx) -> list[tuple[str, int]]:
    """Model kinds and seeds whose activations are cached."""
    plan = [(kind, seed) for kind in TRAINED_KINDS for seed in ctx.cfg["seeds"]]
    return plan + [("untrained", ctx.primary), ("masked", ctx.primary)]


def extract_split(ctx: Ctx, split: str) -> None:
    """Cache activations of every planned model at every site for one split."""
    idx = ctx.origins(split)
    for kind, seed in activation_plan(ctx):
        acts = extract(ctx.model(kind, seed), ctx.prep, idx, ctx.cfg["sites"], ctx.device)
        for site, values in acts.items():
            path = ctx.store.act_path(kind, seed, site, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, values)


def stage_extract(ctx: Ctx) -> None:
    """Extract training and validation activations (test stays locked)."""
    _require(ctx, "forecast")
    _check_gate(ctx, "forecast")
    for split in ("train", "val"):
        extract_split(ctx, split)
    _mark(ctx, "extract")


# --------------------------------------------------------------------------- sparse autoencoders


def _rows(ctx: Ctx, kind: str, seed: int, site: str, split: str) -> np.ndarray:
    h = ctx.store.load_act(kind, seed, site, split)
    return h.reshape(-1, h.shape[-1])


def rq1_rows(ctx: Ctx, kind: str, seed: int, site: str, split: str, tags: list[str],
             pca_q: list[int]) -> list[dict[str, Any]]:
    """Reconstruction and forecast-preservation metrics at one site and split."""
    prep, idx = ctx.prep, ctx.origins(split)
    model = ctx.model(kind, seed)
    h = ctx.store.load_act(kind, seed, site, split)
    y = prep.targets[idx]
    clean = predict(model, prep, idx, ctx.device, ctx.scale)
    clean_mse, clean_sd = float(((clean - y) ** 2).mean()), float(clean.std())
    train_mean = _rows(ctx, kind, seed, site, "train").mean(axis=0)
    base = {"model": kind, "seed": seed, "site": site, "split": split, "clean_mse": clean_mse}
    rows = []

    def finish(row: dict[str, Any], h_hat: np.ndarray, replacement) -> None:
        pred = predict(model, prep, idx, ctx.device, ctx.scale, site_fn=iv.replace_site(site, replacement))
        mse = float(((pred - y) ** 2).mean())
        drift = float(np.sqrt(((pred - clean) ** 2).mean()) / clean_sd)
        per_ind = np.sqrt(((pred - clean) ** 2).mean(axis=0)) / clean_sd
        rows.append({**base, **row, "recon_r2_vs_train_mean": reconstruction_r2(h, h_hat, train_mean),
                     "replacement_mse": mse, "rel_mse_degradation": (mse - clean_mse) / clean_mse,
                     "drift_norm": drift, "drift_norm_max_industry": float(per_ind.max())})

    for tag in tags:
        path = ctx.store.sae_path(kind, seed, site, tag)
        if not path.exists():
            continue
        sae = load_sae(str(path)).to(ctx.device)
        stats = latent_stats(encode_np(sae, h, ctx.device))
        method = {"dense": "dense_ae", "random": "random_dict"}.get(tag, "sae")
        finish({"method": method, "k": sae.k, "mean_l0": stats["mean_l0"], "dead_ratio": stats["dead_ratio"]},
               reconstruct_np(sae, h, ctx.device), lambda t, s=sae: s(t)[0])
    if pca_q and ctx.store.pca_path(kind, seed, site).exists():
        z = np.load(ctx.store.pca_path(kind, seed, site))
        pca = PCA(mean=z["mean"], components=z["components"], explained=z["explained"])
        for q in pca_q:
            comp = torch.from_numpy(pca.components[:q]).to(ctx.device)
            mean = torch.from_numpy(pca.mean).to(ctx.device)
            finish({"method": "pca", "k": q, "mean_l0": float(q), "dead_ratio": 0.0},
                   pca.reconstruct(h, q), lambda t, c=comp, m=mean: (t - m) @ c.T @ c + m)
    return rows


def _fit_sae(ctx: Ctx, kind: str, seed: int, site: str, k: int | None) -> None:
    scfg = ctx.cfg["sae"]
    path = ctx.store.sae_path(kind, seed, site, "dense" if k is None else f"k{k}")
    path.parent.mkdir(parents=True, exist_ok=True)
    sae, info = train_sae(_rows(ctx, kind, seed, site, "train"), _rows(ctx, kind, seed, site, "val"),
                          scfg["n_latents"], k, scfg, seed, ctx.device)
    save_sae(sae, info, str(path))


def choose_k(val_rows: list[dict[str, Any]], k_grid: list[int], max_drift: float) -> dict[str, Any]:
    """Smallest K whose normalised prediction drift is within the limit (largest K otherwise)."""
    drift = {int(r["k"]): r["drift_norm"] for r in val_rows if r["method"] == "sae"}
    ok = [k for k in sorted(k_grid) if drift.get(k, np.inf) <= max_drift]
    return {"k": int(ok[0] if ok else max(k_grid)), "qualified": bool(ok), "drift_norm_by_k": drift,
            "max_drift": max_drift}


def stage_sae(ctx: Ctx) -> None:
    """Train autoencoders and baselines, choose K by the drift rule, and write RQ1 metrics."""
    _require(ctx, "extract")
    cfg, scfg, primary = ctx.cfg, ctx.cfg["sae"], ctx.primary
    sites, prim_sites = cfg["sites"], sorted(set(cfg["primary_sites"].values()))
    for kind in TRAINED_KINDS:  # primary seed: full K grid, dense control, PCA, every site
        for site in sites:
            for k in scfg["k_grid"] + [None]:
                _fit_sae(ctx, kind, primary, site, k)
            pca = PCA.fit(_rows(ctx, kind, primary, site, "train"))
            np.savez(ctx.store.pca_path(kind, primary, site), mean=pca.mean,
                     components=pca.components, explained=pca.explained)
    rule_site = scfg["k_rule"]["site"]
    tags = [f"k{k}" for k in scfg["k_grid"]]
    choice = choose_k(rq1_rows(ctx, "itransformer", primary, rule_site, "val", tags, []),
                      scfg["k_grid"], scfg["k_rule"]["max_drift"])
    write_json(ctx.run_dir / "k_choice.json", {**choice, "site": rule_site, "seed": primary})
    k_star = choice["k"]
    for kind in TRAINED_KINDS:  # replication seeds at the chosen K, primary sites
        for seed in cfg["seeds"]:
            if seed != primary:
                for site in prim_sites:
                    _fit_sae(ctx, kind, seed, site, k_star)
    for site in prim_sites:  # controls: untrained model and random dictionary
        _fit_sae(ctx, "untrained", primary, site, k_star)
        rows = _rows(ctx, "itransformer", primary, site, "train")
        set_seed(scfg.get("random_dict_seed", 2026))
        random_sae = TopKSAE(rows.shape[1], scfg["n_latents"], k_star,
                             init_mean=torch.from_numpy(rows.mean(axis=0)).float())
        save_sae(random_sae.eval(), {"note": "untrained random dictionary control"},
                 str(ctx.store.sae_path("itransformer", primary, site, "random")))
    out = []
    for kind in TRAINED_KINDS:
        for seed in cfg["seeds"]:
            for site in (sites if seed == primary else prim_sites):
                for split in ("train", "val"):
                    out += rq1_rows(ctx, kind, seed, site, split,
                                    tags + ["dense", "random"] if seed == primary else [f"k{k_star}"],
                                    scfg["pca_q"] if seed == primary else [])
    pd.DataFrame(out).to_csv(ctx.store.table("sae_metrics.csv"), index=False)
    _mark(ctx, "sae", {"k_star": k_star})
    frame = pd.DataFrame(out)
    print(frame[(frame.split == "val") & (frame.seed == primary) & (frame.method == "sae")]
          [["model", "site", "k", "recon_r2_vs_train_mean", "rel_mse_degradation", "drift_norm",
            "dead_ratio"]].to_string(index=False))
    print(f"chosen K = {k_star} (qualified: {choice['qualified']})")


# --------------------------------------------------------------------------- entry point


def main() -> None:
    """Parse arguments and run one stage."""
    from src.study2 import analysis, secondary  # imported here to keep module import light

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True,
                        choices=["smoke", "prepare", "forecast", "extract", "sae", "centred", "select",
                                 "diagnostics", "test", "report", "approve"])
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--gate", choices=["protocol", "forecast", "manifest"])
    parser.add_argument("--approved-by")
    args = parser.parse_args()
    cfg = load_study_config(args.config)
    unlocked = args.unlock_test or (args.stage == "smoke" and bool(cfg.get("smoke")))
    ctx = Ctx(cfg, args.config, unlocked=unlocked and args.stage in ("test", "smoke", "report"))
    if args.stage == "smoke":
        if not ctx.smoke:
            raise GateError("The smoke stage requires a config with smoke: true.")
        for stage in (stage_prepare, stage_forecast, stage_extract, stage_sae, analysis.stage_select,
                      secondary.stage_diagnostics, analysis.stage_test, analysis.stage_report):
            stage(ctx)
    elif args.stage == "approve":
        if not args.gate or not args.approved_by:
            raise GateError("--stage approve requires --gate and --approved-by.")
        stage_approve(ctx, args.gate, args.approved_by)
    elif args.stage == "test":
        if not args.unlock_test:
            raise GateError("The test stage reads held-out data; pass --unlock-test on the "
                            "researcher's explicit authorisation.")
        analysis.stage_test(ctx)
    else:
        if ctx.reuse and args.stage in UPSTREAM_STAGES:
            raise GateError(f"Run '{cfg['run_name']}' reuses the artefacts of '{ctx.reuse}'; "
                            f"stage '{args.stage}' would overwrite them and is not allowed.")
        {"centred": stage_centred, "prepare": stage_prepare, "forecast": stage_forecast, "extract": stage_extract,
         "sae": stage_sae, "select": analysis.stage_select,
         "diagnostics": secondary.stage_diagnostics, "report": analysis.stage_report}[args.stage](ctx)


if __name__ == "__main__":
    main()
