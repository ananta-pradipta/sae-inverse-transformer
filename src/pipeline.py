"""Command-line pipeline with restartable stages and approval gates.

Usage:
    python -m src.pipeline --config configs/smoke.yaml --stage smoke
    python -m src.pipeline --config configs/main.yaml --stage prepare
    python -m src.pipeline --config configs/main.yaml --stage forecast
    python -m src.pipeline --config configs/main.yaml --stage extract
    python -m src.pipeline --config configs/main.yaml --stage sae
    python -m src.pipeline --config configs/main.yaml --stage select
    python -m src.pipeline --config configs/main.yaml --stage test --unlock-test
    python -m src.pipeline --config configs/main.yaml --stage report
    python -m src.pipeline --config configs/main.yaml --stage approve --gate protocol --approved-by NAME

Gates (bypassed only when the config sets ``smoke: true``):
    extract requires an approved forecast-readiness record;
    select  requires an approved, hash-matching pre-registration protocol;
    test    requires --unlock-test and an approved, hash-matching selection manifest.
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from src import data as data_mod
from src import evaluate as ev
from src import interventions as iv
from src.baselines import classical_forecasts, forecast_metrics
from src.concepts import CONCEPTS, compute_proxies, group_index, persistence_diagnostic
from src.extract_activations import extract
from src.models.representation_baselines import PCA
from src.select_features import (choose_h1_site, concept_industry_mask, matched_control_features,
                                 random_unit_directions, select_candidate)
from src.statistics import bootstrap_statistic, bootstrap_summary
from src.store import Store
from src.train_forecaster import load_forecaster, predict, train_forecaster
from src.train_sae import encode_np, load_sae, save_sae, train_sae
from src.utils import (env_info, get_device, load_config, read_json, sha256_file, sha256_obj,
                       utc_now, write_json)

PREREG = Path("preregistration")
KINDS = ["itransformer", "mlp"]


class GateError(RuntimeError):
    """Raised when a stage is requested before its approval gate is satisfied."""


# --------------------------------------------------------------------------- context


class Ctx:
    """Run context: configuration, store, device, and lazily loaded data."""

    def __init__(self, cfg: dict[str, Any], config_path: str | Path = "", unlocked: bool = False) -> None:
        self.cfg = cfg
        self.config_path = Path(config_path) if config_path else None
        self.groups = load_config(cfg["groups_file"])
        self.run_dir = Path("outputs") / cfg["run_name"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.processed = Path(cfg["data"]["processed_dir"])
        self.store = Store(self.run_dir, self.processed, unlocked=unlocked)
        self.device = get_device(cfg.get("device", "auto"))
        self.smoke = bool(cfg.get("smoke", False))
        self.scale = float(cfg["data"]["target_scale"])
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
            self._proxies = {c: z[c] for c in CONCEPTS}
        return self._proxies

    @property
    def group_ids(self) -> np.ndarray:
        return group_index(self.prep.industries, self.groups)

    def key(self, sections: list[str]) -> str:
        """Hash of the configuration sections a stage depends on."""
        return sha256_obj({s: self.cfg.get(s) for s in sections} | {"groups": self.groups})

    def model(self, kind: str, seed: int):
        return load_forecaster(str(self.store.ckpt(kind, seed)), self.device)[0]

    def sae_plan(self) -> list[tuple[str, int, str, list[str]]]:
        """List (kind, seed, site, autoencoder tags) to train and evaluate."""
        cfg, plan = self.cfg, []
        kp = cfg["sae"]["k_primary"]
        for seed in cfg["seeds"]:
            ks = [kp] + (cfg["sae"]["k_sensitivity"] if seed == cfg["primary_seed"] else [])
            for site in cfg["sites"]:
                plan.append(("itransformer", seed, site, [f"k{k}" for k in ks] + ["dense"]))
        for seed in cfg["mlp_sae_seeds"]:
            for site in cfg["mlp_sites"]:
                plan.append(("mlp", seed, site, [f"k{kp}"]))
        return plan


STAGE_SECTIONS = {
    "prepare": ["data", "concepts"],
    "forecast": ["data", "concepts", "forecaster", "baselines", "seeds", "primary_seed"],
    "extract": ["data", "concepts", "forecaster", "baselines", "seeds", "primary_seed", "sites",
                "mlp_sites"],
    "sae": ["data", "concepts", "forecaster", "baselines", "seeds", "primary_seed", "sites",
            "mlp_sites", "sae", "mlp_sae_seeds"],
    "select": ["data", "concepts", "forecaster", "baselines", "seeds", "primary_seed", "sites",
               "mlp_sites", "sae", "mlp_sae_seeds", "selection", "thresholds", "interventions"],
}


def _done(ctx: Ctx, stage: str) -> bool:
    marker = ctx.run_dir / "_stages" / f"{stage}.json"
    return marker.exists() and read_json(marker)["key"] == ctx.key(STAGE_SECTIONS[stage])


def _mark(ctx: Ctx, stage: str, extra: dict[str, Any] | None = None) -> None:
    write_json(ctx.run_dir / "_stages" / f"{stage}.json",
               {"key": ctx.key(STAGE_SECTIONS[stage]), "utc": utc_now(),
                "git_commit": env_info()["git_commit"], **(extra or {})})
    write_json(ctx.run_dir / "manifest.json",
               {"env": env_info(), "config_sha256": sha256_obj(ctx.cfg), "smoke": ctx.smoke,
                "note": "SMOKE RUN, NOT EVIDENCE" if ctx.smoke else "",
                "stages": {p.stem: read_json(p) for p in sorted((ctx.run_dir / "_stages").glob("*.json"))}})
    with open(ctx.run_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(ctx.cfg, handle, sort_keys=False)


def _require(ctx: Ctx, stage: str) -> None:
    if not _done(ctx, stage):
        raise GateError(f"Stage '{stage}' has not completed for the current configuration.")


# --------------------------------------------------------------------------- approvals


def _approvals() -> list[dict[str, Any]]:
    path = PREREG / "approvals.json"
    return read_json(path) if path.exists() else []


def is_approved(gate: str, sha: str) -> bool:
    """Whether a gate has an approval record matching the given hash."""
    return any(a["gate"] == gate and a["sha256"] == sha for a in _approvals())


def gate_target(ctx: Ctx, gate: str) -> Path:
    """File whose hash is approved for a gate."""
    return {"protocol": PREREG / "protocol.md",
            "forecast": ctx.run_dir / "forecast_readiness.json",
            "manifest": ctx.store.selection_dir() / "feature_selection_manifest.json"}[gate]


def bound_files(ctx: Ctx) -> dict[str, str]:
    """Hashes of the files an approval is bound to besides its target.

    Covers the experiment configuration, the industry grouping, and the raw
    data file. A change to any of them after approval closes the gate.
    """
    paths = [p for p in (ctx.config_path, Path(ctx.cfg["groups_file"])) if p is not None]
    data_cfg = ctx.cfg["data"]
    if data_cfg["source"] == "french49":
        paths.append(Path(data_cfg["raw_dir"]) / data_cfg["url"].rsplit("/", 1)[-1])
    return {str(p): sha256_file(p) for p in paths if p.exists()}


def tracked_code_dirty() -> bool | None:
    """Whether src/, configs/, or the protocol differ from the last commit (None outside Git)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs",
                              str(PREREG / "protocol.md")], capture_output=True, text=True, check=True)
        return bool(out.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def stage_approve(ctx: Ctx, gate: str, approved_by: str) -> None:
    """Record a researcher approval. Run only on the researcher's explicit instruction.

    The record binds the approved file to the configuration files, the raw
    data file, and the Git commit of the implementation. Approval is refused
    while src/, configs/, or the protocol have uncommitted changes, so the
    recorded commit identifies the approved implementation state.
    """
    target = gate_target(ctx, gate)
    if not target.exists():
        raise GateError(f"Nothing to approve: {target} does not exist.")
    if not ctx.smoke and tracked_code_dirty():
        raise GateError("Uncommitted changes in src/, configs/, or the protocol. Commit first so "
                        "the approval records an exact implementation state.")
    sha = sha256_file(target)
    record = {"gate": gate, "sha256": sha, "file": str(target), "approved_by": approved_by,
              "approved_utc": utc_now(), "git_commit": env_info()["git_commit"],
              "run_name": ctx.cfg["run_name"], "bound_files": bound_files(ctx)}
    write_json(PREREG / "approvals.json", _approvals() + [record])
    if gate == "protocol":
        (PREREG / "protocol.sha256").write_text(f"{sha}  protocol.md  {record['approved_utc']}\n")
    if gate == "manifest":
        shutil.copy(target, PREREG / "feature_selection_manifest.json")
    print(f"Recorded approval of gate '{gate}' ({sha[:12]}) by {approved_by}.")


def _check_gate(ctx: Ctx, gate: str) -> None:
    if ctx.smoke:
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
    current = bound_files(ctx)
    changed = [p for p, h in records[-1].get("bound_files", {}).items() if current.get(p) != h]
    if changed:
        raise GateError(f"Gate '{gate}': files changed since approval: {changed}. Record the "
                        f"change in preregistration/amendments.md and obtain a new approval.")


# --------------------------------------------------------------------------- prepare


def stage_prepare(ctx: Ctx) -> None:
    """Build the dataset, compute concept proxies, and write the data audit."""
    if _done(ctx, "prepare"):
        print("prepare: cached")
        return
    audit = data_mod.prepare(ctx.cfg["data"], ctx.groups, ctx.processed)
    ctx._prep = None
    prep = ctx.prep
    proxies, rho = compute_proxies(prep.returns, prep.industries, ctx.groups, ctx.cfg["concepts"])
    np.savez_compressed(ctx.processed / "concepts.npz", **proxies)
    np.save(ctx.processed / "trailing_corr.npy", rho)
    labels = data_mod.split_of_dates(prep.dates, ctx.cfg["data"])
    audit["persistence_diagnostic_train"] = persistence_diagnostic(
        prep.returns[labels == "train"], ctx.cfg["concepts"]["acf_lags"])
    coverage = []
    for split in ("train", "val", "test"):
        idx = prep.origins[split]  # counts of defined proxies are part of the data audit
        for c in CONCEPTS:
            mask = concept_industry_mask(c, ctx.group_ids)
            vals = proxies[c][idx][:, mask]
            coverage.append({"split": split, "concept": c, "n_industries": int(mask.sum()),
                             "n_token_rows": int(vals.size),
                             "n_undefined": int((~np.isfinite(vals)).sum())})
    audit["proxy_coverage"] = coverage
    write_json(ctx.run_dir / "data_audit.json", audit)
    pd.DataFrame(audit["splits"]).to_csv(ctx.store.table("data_audit.csv"), index=False)
    pd.DataFrame(coverage).to_csv(ctx.store.table("proxy_coverage.csv"), index=False)
    _mark(ctx, "prepare", {"prepared_sha256": audit["prepared_sha256"]})
    print(pd.DataFrame(audit["splits"]).to_string(index=False))


# --------------------------------------------------------------------------- forecast


def _metric_row(name: str, seed: Any, split: str, y: np.ndarray, yhat: np.ndarray,
                ref: np.ndarray, n_params: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    m = forecast_metrics(y, yhat, ref)
    row = {"model": name, "seed": seed, "split": split, "rmse": m["rmse"], "mae": m["mae"],
           "oos_r2_vs_persistence": m["oos_r2_vs_persistence"], "n_params": n_params,
           "n_origins": y.shape[0], "units": "decimal five-day RMS return"}
    return row, m


def _train_all(ctx: Ctx, fcfg: dict[str, Any], kinds: list[str], seeds: list[int]) -> dict[tuple[str, int], dict]:
    infos = {}
    for kind, seed in itertools.product(kinds, seeds):
        ckpt, info = train_forecaster(kind, seed, ctx.prep, fcfg, ctx.scale, ctx.device)
        path = ctx.store.ckpt(kind, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, path)
        write_json(path.with_suffix(".json"), info)
        infos[(kind, seed)] = info
        print(f"forecast: {kind} seed {seed} val RMSE (scaled) {info['best_val_rmse_scaled']:.5f} "
              f"after {info['epochs_run']} epochs")
    return infos


def stage_forecast(ctx: Ctx) -> None:
    """Fit baselines and forecasters, evaluate on train and validation, record the gate."""
    _require(ctx, "prepare")
    if _done(ctx, "forecast"):
        print("forecast: cached")
        return
    cfg, prep = ctx.cfg, ctx.prep
    primary = cfg["primary_seed"]
    classical, notes = classical_forecasts(prep, cfg["baselines"])
    val = prep.origins["val"]
    ref_val_rmse = float(np.sqrt(np.mean((prep.targets[val] - classical["persistence"][val]) ** 2)))

    chosen = {k: dict(cfg["forecaster"]) for k in KINDS}
    infos = _train_all(ctx, cfg["forecaster"], KINDS, [primary])
    val_rmse = infos[("itransformer", primary)]["best_val_rmse_scaled"] / ctx.scale
    tuned = False
    if not val_rmse < ref_val_rmse:
        tuned = True
        grid = cfg["forecaster"]["tuning_grid"]
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        default = {k: cfg["forecaster"][k] for k in grid}
        # Fixed evaluation order: the default setting first, then the grid in the order
        # listed in the config. Exact ties in validation RMSE go to the earliest setting.
        combos.sort(key=lambda c: c != default)
        for kind in KINDS:
            results = []
            for combo in combos:
                _, info = train_forecaster(kind, primary, prep, {**cfg["forecaster"], **combo},
                                           ctx.scale, ctx.device)
                results.append((info["best_val_rmse_scaled"], combo))
                print(f"forecast: tuning {kind} {combo} val RMSE {info['best_val_rmse_scaled']:.5f}")
            best = min(range(len(results)), key=lambda i: (results[i][0], i))
            chosen[kind] = {**cfg["forecaster"], **results[best][1]}
            write_json(ctx.run_dir / f"tuning_{kind}.json",
                       [{"val_rmse_scaled": r, **c} for r, c in results])
    for kind in KINDS:
        seeds = cfg["seeds"] if tuned else [s for s in cfg["seeds"] if s != primary]
        infos.update(_train_all(ctx, chosen[kind], [kind], seeds))

    rows, per_industry = [], []
    pred_dir = ctx.run_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    for split in ("train", "val"):
        idx = prep.origins[split]
        y, ref = prep.targets[idx], classical["persistence"][idx]
        for name, f in classical.items():
            row, m = _metric_row(name, "", split, y, f[idx], ref)
            rows.append(row)
            per_industry.append((name, "", split, m))
        for (kind, seed), info in sorted(infos.items()):
            yhat = predict(ctx.model(kind, seed), prep, idx, ctx.device, ctx.scale)
            np.save(pred_dir / f"{kind}_seed{seed}__{split}.npy", yhat)
            row, m = _metric_row(kind, seed, split, y, yhat, ref, info["n_params"])
            row["train_seconds"] = info["train_seconds"]
            rows.append(row)
            per_industry.append((kind, seed, split, m))
    table = pd.DataFrame(rows)
    table.to_csv(ctx.store.table("forecast_metrics.csv"), index=False)
    pd.DataFrame([{"model": n, "seed": s, "split": sp, "industry": ind,
                   "rmse": m["rmse_per_industry"][i], "mae": m["mae_per_industry"][i]}
                  for n, s, sp, m in per_industry for i, ind in enumerate(prep.industries)]
                 ).to_csv(ctx.store.table("forecast_metrics_per_industry.csv"), index=False)

    v = table[table["split"] == "val"]
    primary_rmse = float(v[(v.model == "itransformer") & (v.seed == primary)]["rmse"].iloc[0])
    readiness = {
        "gate": "validation RMSE of the primary-seed iTransformer below five-day persistence",
        "gate_passed": bool(primary_rmse < ref_val_rmse),
        "primary_seed": primary, "itransformer_val_rmse": primary_rmse,
        "persistence_val_rmse": ref_val_rmse,
        "val_rmse_by_model": {f"{r.model}|{r.seed}": r.rmse for r in v.itertuples()},
        "tuning_grid_used": tuned,
        "chosen_hyperparameters": {k: {h: chosen[k][h] for h in ("lr", "dropout", "weight_decay")}
                                   for k in KINDS},
        "ewma": notes,
        "note": ("SMOKE RUN, NOT EVIDENCE" if ctx.smoke else
                 "Researcher decision required before activation extraction."),
    }
    write_json(ctx.run_dir / "forecast_readiness.json", readiness)
    _mark(ctx, "forecast")
    print(v[["model", "seed", "rmse", "mae", "oos_r2_vs_persistence"]].to_string(index=False))
    print(f"forecast readiness gate passed: {readiness['gate_passed']}")


# --------------------------------------------------------------------------- extract


def _extract_split(ctx: Ctx, store: Store, split: str) -> None:
    for kind in KINDS:
        sites = ctx.cfg["sites"] if kind == "itransformer" else ctx.cfg["mlp_sites"]
        seeds = ctx.cfg["seeds"] if kind == "itransformer" else ctx.cfg["mlp_sae_seeds"]
        for seed in seeds:
            acts = extract(ctx.model(kind, seed), ctx.prep, store.origins(ctx.prep, split), sites,
                           ctx.device)
            for site, arr in acts.items():
                path = store.act_path(kind, seed, site, split)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, arr)
            write_json(store.act_path(kind, seed, sites[0], split).parent / f"meta__{split}.json",
                       {"split": split, "sites": sites, "shape": list(arr.shape),
                        "checkpoint_sha256": sha256_file(store.ckpt(kind, seed)),
                        "industries": ctx.prep.industries,
                        "origin_dates": [str(d) for d in ctx.prep.dates[ctx.prep.origins[split]]],
                        "dtype": "float32"})


def stage_extract(ctx: Ctx) -> None:
    """Cache frozen train and validation activations at the configured sites."""
    _require(ctx, "forecast")
    _check_gate(ctx, "forecast")
    if _done(ctx, "extract"):
        print("extract: cached")
        return
    for split in ("train", "val"):
        _extract_split(ctx, ctx.store, split)
    _mark(ctx, "extract")
    print("extract: done")


# --------------------------------------------------------------------------- sae


def _rq1_rows(ctx: Ctx, store: Store, splits: list[str]) -> pd.DataFrame:
    rows = []
    for kind, seed, site, tags in ctx.sae_plan():
        model = ctx.model(kind, seed)
        for split in splits:
            rows += ev.representation_rows(store, ctx.prep, model, kind, seed, site, split, tags,
                                           ctx.cfg["sae"]["pca_q"], ctx.scale, ctx.device)
    return pd.DataFrame(rows)


def stage_sae(ctx: Ctx) -> None:
    """Fit sparse autoencoders and representation baselines; score train and validation."""
    _require(ctx, "extract")
    if _done(ctx, "sae"):
        print("sae: cached")
        return
    scfg = ctx.cfg["sae"]
    for kind, seed, site, tags in ctx.sae_plan():
        train = ctx.store.load_act(kind, seed, site, "train")
        val = ctx.store.load_act(kind, seed, site, "val")
        tr_rows, va_rows = train.reshape(-1, train.shape[-1]), val.reshape(-1, val.shape[-1])
        pca = PCA.fit(tr_rows)
        path = ctx.store.pca_path(kind, seed, site)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=pca.mean, components=pca.components, explained=pca.explained)
        for tag in tags:
            k = None if tag == "dense" else int(tag[1:])
            sae, info = train_sae(tr_rows, va_rows, scfg["n_latents"], k, scfg, seed, ctx.device)
            info.update({"forecaster_seed": seed, "sae_seed": seed, "site": site, "model": kind})
            save_sae(sae, info, str(ctx.store.sae_path(kind, seed, site, tag)))
            print(f"sae: {kind} seed {seed} {site} {tag} val MSE {info['best_val_mse']:.6f} "
                  f"({info['epochs_run']} epochs)")
    table = _rq1_rows(ctx, ctx.store, ["train", "val"])
    table.to_csv(ctx.store.table("sae_metrics.csv"), index=False)
    _mark(ctx, "sae")
    v = table[(table.split == "val") & (table.method == "sae")]
    print(v[["model", "seed", "site", "k", "mean_l0", "dead_ratio", "recon_r2_vs_train_mean",
             "rel_rmse_degradation"]].to_string(index=False))


# --------------------------------------------------------------------------- select


def _entry_key(kind: str, seed: int, site: str, method: str, concept: str) -> str:
    return f"{kind}|{seed}|{site}|{method}|{concept}"


def stage_select(ctx: Ctx) -> None:
    """Validation-only candidate selection; writes the selection manifest and controls."""
    _require(ctx, "sae")
    _check_gate(ctx, "protocol")
    if _done(ctx, "select"):
        print("select: cached")
        return
    cfg, prep = ctx.cfg, ctx.prep
    store = Store(ctx.run_dir, ctx.processed, unlocked=False)  # selection never sees test data
    sel, icfg, kp = cfg["selection"], cfg["interventions"], cfg["sae"]["k_primary"]
    val = store.origins(prep, "val")
    proxies = {c: ctx.proxies[c][val] for c in CONCEPTS}
    entries: dict[str, dict[str, Any]] = {}
    for kind, seed, site, _ in ctx.sae_plan():
        methods = sel["methods"] if kind == "itransformer" else ["sae"]
        for method in methods:
            feats = ev.rep_features(store, kind, seed, site, method, "val", kp, ctx.device)
            for concept in CONCEPTS:
                rec = select_candidate(feats, proxies[concept],
                                       concept_industry_mask(concept, ctx.group_ids),
                                       method in sel["active_rule_methods"], sel)
                entries[_entry_key(kind, seed, site, method, concept)] = {
                    "model": kind, "seed": seed, "site": site, "method": method,
                    "k": kp if method == "sae" else None, "concept": concept, **rec}

    # Frozen controls for interventions at the intervention site.
    controls: dict[str, np.ndarray] = {}
    site = icfg["site"]
    for kind, seed in sorted({(k, s) for k, s, st, _ in ctx.sae_plan() if st == site}):
        sae = load_sae(str(store.sae_path(kind, seed, site, f"k{kp}")))
        z_val = encode_np(sae, store.load_act(kind, seed, site, "val"), ctx.device)
        selected = {entries[_entry_key(kind, seed, site, "sae", c)]["feature"] for c in CONCEPTS}
        selected.discard(None)
        for ci, concept in enumerate(CONCEPTS):
            entry = entries[_entry_key(kind, seed, site, "sae", concept)]
            if entry["feature"] is None:
                continue
            j = entry["feature"]
            entry["matched_controls"] = matched_control_features(
                z_val, j, selected, icfg["n_matched_features"], sel)
            dirs = random_unit_directions(icfg["n_random_directions"], sae.d_in,
                                          [cfg["statistics"]["seed"], seed, ci, KINDS.index(kind)])
            controls[_entry_key(kind, seed, site, "sae", concept)] = dirs
            if concept == "C1":
                res = ev.run_concept_interventions(
                    ctx.model(kind, seed), prep, val, z_val[:, :, j], proxies[concept],
                    concept_industry_mask(concept, ctx.group_ids), sae.direction(j).detach().cpu().numpy(), dirs,
                    [], {**icfg, "alphas": [-1.0]}, ctx.scale, ctx.device)
                if res is not None:
                    other = np.abs(res["deltas"][:, 1:, 0, :])
                    mask = np.ones(other.shape, dtype=bool)
                    mask[np.arange(len(res["src"])), :, res["src"]] = False
                    entry["breadth_threshold"] = float(np.percentile(other[mask],
                                                                     icfg["breadth_percentile"]))
    np.savez(store.selection_dir() / "controls.npz", **controls)

    metrics = pd.read_csv(store.table("sae_metrics.csv"))
    m = metrics[(metrics.model == "itransformer") & (metrics.seed == cfg["primary_seed"])
                & (metrics.method == "sae") & (metrics.k == kp) & (metrics.split == "val")]
    val_metrics = {r.site: {"r2": r.recon_r2_vs_train_mean,
                            "rel_rmse_degradation": r.rel_rmse_degradation} for r in m.itertuples()}
    h1_site, qualified = choose_h1_site(val_metrics, sel["contextual_sites"],
                                        cfg["thresholds"]["h1_r2"],
                                        cfg["thresholds"]["h1_rel_rmse_degradation"],
                                        sel["h1_fallback_site"])
    protocol = PREREG / "protocol.md"
    manifest = {
        "note": "SMOKE RUN, NOT EVIDENCE" if ctx.smoke else "Validation-only selection; no test data.",
        "config_sha256": sha256_obj(cfg),
        "prepared_sha256": sha256_file(ctx.processed / "prepared.npz"),
        "protocol_sha256": sha256_file(protocol) if protocol.exists() else None,
        "checkpoints": {str(p.relative_to(ctx.run_dir)): sha256_file(p)
                        for p in sorted((ctx.run_dir / "checkpoints").rglob("*.pt"))},
        "controls_sha256": sha256_file(store.selection_dir() / "controls.npz"),
        "h1": {"site": h1_site, "qualified_on_validation": qualified, "validation_metrics": val_metrics},
        "selection_parameters": sel, "intervention_parameters": icfg,
        "entries": entries,
    }
    write_json(store.selection_dir() / "feature_selection_manifest.json", manifest)
    pd.DataFrame(entries.values()).to_csv(store.table("feature_selection.csv"), index=False)
    _mark(ctx, "select")
    table = pd.DataFrame(entries.values())
    show = table[(table.method == "sae") & (table.seed == cfg["primary_seed"])]
    print(show[["model", "site", "concept", "feature", "sign", "val_score", "coverage"]].to_string(index=False))
    print(f"select: H1 site {h1_site} (qualified on validation: {qualified})")


# --------------------------------------------------------------------------- test


def stage_test(ctx: Ctx, unlock: bool) -> None:
    """Single locked evaluation on the held-out test split."""
    _require(ctx, "select")
    if not (unlock or ctx.smoke):
        raise GateError("The test stage requires --unlock-test.")
    _check_gate(ctx, "manifest")
    cfg, prep = ctx.cfg, ctx.prep
    store = Store(ctx.run_dir, ctx.processed, unlocked=True)
    manifest = read_json(store.selection_dir() / "feature_selection_manifest.json")
    for name, sha in manifest["checkpoints"].items():
        if sha256_file(ctx.run_dir / name) != sha:
            raise GateError(f"Checkpoint {name} changed after the selection manifest was frozen.")
    entries = manifest["entries"]
    controls = np.load(store.selection_dir() / "controls.npz")
    stat, sel, icfg, thr = cfg["statistics"], cfg["selection"], cfg["interventions"], cfg["thresholds"]
    kp, primary = cfg["sae"]["k_primary"], cfg["primary_seed"]
    test = store.origins(prep, "test")
    n_dates = len(test)
    proxies = {c: ctx.proxies[c][test] for c in CONCEPTS}
    masks = {c: concept_industry_mask(c, ctx.group_ids) for c in CONCEPTS}
    out_dir = ctx.run_dir / "test"
    out_dir.mkdir(exist_ok=True)

    _extract_split(ctx, store, "test")

    # Forecast performance on test.
    classical, _ = classical_forecasts(prep, cfg["baselines"])
    y, ref = prep.targets[test], classical["persistence"][test]
    rows, preds = [], {}
    for name, f in classical.items():
        rows.append(_metric_row(name, "", "test", y, f[test], ref)[0])
        preds[name] = f[test]
    for kind in KINDS:
        for seed in cfg["seeds"]:
            yhat = predict(ctx.model(kind, seed), prep, test, ctx.device, ctx.scale)
            np.save(ctx.run_dir / "predictions" / f"{kind}_seed{seed}__test.npy", yhat)
            rows.append(_metric_row(kind, seed, "test", y, yhat, ref)[0])
            if seed == primary:
                preds[kind] = yhat
    pd.DataFrame(rows).to_csv(store.table("forecast_metrics_test.csv"), index=False)
    se = {k: ((y - v) ** 2).mean(axis=1) for k, v in preds.items()}
    diffs = []
    for name in [k for k in se if k != "itransformer"]:
        obs, boot = bootstrap_statistic(lambda i, n=name: (se[n][i] - se["itransformer"][i]).mean(axis=1),
                                        n_dates, stat["block_length"], stat["n_boot"], stat["seed"])
        diffs.append({"comparison": f"MSE({name}) - MSE(itransformer), primary seed",
                      **bootstrap_summary(obs, boot)})
    pd.DataFrame(diffs).to_csv(store.table("forecast_differences_test.csv"), index=False)

    # RQ1 on test, and the H1 decision at the site fixed on validation.
    rq1 = _rq1_rows(ctx, store, ["test"])
    rq1.to_csv(store.table("sae_metrics_test.csv"), index=False)
    h1_row = rq1[(rq1.model == "itransformer") & (rq1.seed == primary) & (rq1.method == "sae")
                 & (rq1.k == kp) & (rq1.site == manifest["h1"]["site"])].iloc[0]
    h1 = {"site": manifest["h1"]["site"], "test_recon_r2": float(h1_row.recon_r2_vs_train_mean),
          "test_rel_rmse_degradation": float(h1_row.rel_rmse_degradation),
          "thresholds": {"r2": thr["h1_r2"], "rel_rmse_degradation": thr["h1_rel_rmse_degradation"]},
          "supported": bool(h1_row.recon_r2_vs_train_mean >= thr["h1_r2"]
                            and h1_row.rel_rmse_degradation <= thr["h1_rel_rmse_degradation"])}
    write_json(out_dir / "h1_decision.json", h1)

    # RQ2: held-out association of frozen candidates.
    concept_rows, results, feature_cols = [], {}, {}
    groups: dict[tuple, list[dict]] = {}
    for e in entries.values():
        groups.setdefault((e["model"], e["seed"], e["site"], e["method"]), []).append(e)
    selectivity = []
    for (kind, seed, site, method), group in groups.items():
        feats = ev.rep_features(store, kind, seed, site, method, "test", kp, ctx.device)
        for e in group:
            key = _entry_key(kind, seed, site, method, e["concept"])
            row = {k: e[k] for k in ("model", "seed", "site", "method", "concept", "feature", "sign",
                                     "val_score")}
            if e["feature"] is None:
                results[key] = None
                concept_rows.append({**row, **ev.missing_result(), "note": "no qualifying candidate"})
                continue
            col = feats[:, :, e["feature"]].astype(np.float64)
            feature_cols[key] = col
            c = e["concept"]
            if method == "sae" or seed == primary:
                res = ev.concept_test(col, proxies[c], masks[c], e["sign"], stat, sel["min_obs"])
            else:
                score, cov = ev.association(col, proxies[c], masks[c], sel["min_obs"])
                res = {**ev.missing_result(), "estimate": float(e["sign"] * score), "p_raw": np.nan,
                       "coverage": float(cov)}
            results[key] = res
            concept_rows.append({**row, **res, "active_rate_test": float((col > 0).mean())})
            if method == "sae":
                for other in CONCEPTS:
                    score, _ = ev.association(col, proxies[other], masks[other], sel["min_obs"])
                    selectivity.append({"model": kind, "seed": seed, "site": site,
                                        "selected_for": c, "proxy": other,
                                        "oriented_rho": float(e["sign"] * score)})
    pd.DataFrame(concept_rows).to_csv(store.table("concept_test.csv"), index=False)
    pd.DataFrame(selectivity).to_csv(store.table("concept_selectivity.csv"), index=False)

    # RQ3: interventions at the intervention site.
    site = icfg["site"]
    alphas = icfg["alphas"]
    a_abl = alphas.index(-1.0)
    summary, cross, extras, neg = [], [], [], []
    h3 = {}
    for kind, seed in sorted({(k, s) for k, s, st, _ in ctx.sae_plan() if st == site}):
        model = ctx.model(kind, seed)
        sae = load_sae(str(store.sae_path(kind, seed, site, f"k{kp}")))
        z = encode_np(sae, store.load_act(kind, seed, site, "test"), ctx.device)
        contrasts: dict[str, Any] = {}
        t1 = (None, None)
        for concept in CONCEPTS:
            key = _entry_key(kind, seed, site, "sae", concept)
            e = entries[key]
            contrasts[concept] = None
            if e["feature"] is None:
                continue
            j = e["feature"]
            matched = [(sae.direction(c).detach().cpu().numpy(), z[:, :, c]) for c in e.get("matched_controls", [])]
            res = ev.run_concept_interventions(model, prep, test, z[:, :, j], proxies[concept],
                                               masks[concept], sae.direction(j).detach().cpu().numpy(),
                                               controls[key], matched, icfg, ctx.scale, ctx.device)
            if res is None:
                continue
            tag = {"model": kind, "seed": seed, "site": site, "concept": concept, "feature": j}
            np.savez_compressed(out_dir / f"interventions__{kind}_seed{seed}__{concept}.npz",
                                alphas=np.array(alphas), **{k: v for k, v in res.items() if k != "n_random"})
            summary += [{**tag, **r} for r in ev.summarize_interventions(res, alphas)]
            contrast = ev.ablation_contrast(res, alphas)
            contrasts[concept] = (contrast, res["rows"])
            aligned = results.get(key) or {}
            extras.append({**tag, "measure": "ablation all-effect: targeted minus random direction",
                           **ev.ratio_bootstrap(*ev._per_date(contrast, res["rows"], n_dates), stat),
                           "n_examples": int(res["rows"].size),
                           "activation_coverage": res["activation_coverage"],
                           "sampling_coverage": res["sampling_coverage"],
                           "frozen_sign": e["sign"],
                           "heldout_oriented_rho": aligned.get("estimate"),
                           "heldout_rho_ci_low": aligned.get("ci_low"),
                           "heldout_rho_ci_high": aligned.get("ci_high")})
            if concept == "T1":
                t1 = (res, e["sign"])
            n_r = res["n_random"]
            targeted = res["deltas"][:, 0, a_abl, :]
            random_mean = res["deltas"][:, 1:1 + n_r, a_abl, :]
            mats = {"targeted": iv.source_target_matrix(targeted, res["src"], z.shape[1])}
            rand = [iv.source_target_matrix(random_mean[:, r], res["src"], z.shape[1]) for r in range(n_r)]
            mats["random_direction"] = {"signed": np.mean([m["signed"] for m in rand], axis=0),
                                        "abs": np.mean([m["abs"] for m in rand], axis=0),
                                        "count": rand[0]["count"]}
            for control, mat in mats.items():
                for i in np.flatnonzero(mat["count"]):
                    for q in range(z.shape[1]):
                        cross.append({**tag, "alpha": -1.0, "control": control,
                                      "source": prep.industries[i], "target": prep.industries[q],
                                      "count": int(mat["count"][i]),
                                      "mean_signed_effect": mat["signed"][i, q],
                                      "mean_abs_effect": mat["abs"][i, q]})
            if kind == "mlp":
                worst = iv.max_offdiagonal(res["deltas"], res["src"])
                neg.append({**tag, "control": "attention-free MLP off-diagonal", "max_abs_offdiag": worst,
                            "tolerance": icfg["offdiag_tolerance"],
                            "passed": bool(worst <= icfg["offdiag_tolerance"])})
            if concept == "C2":
                loc = (iv.group_localization(targeted, res["src"], ctx.group_ids)
                       - iv.group_localization(random_mean, res["src"], ctx.group_ids).mean(axis=1))
                extras.append({**tag, "measure": "C2 same-group minus outside-group abs effect: "
                               "targeted minus random direction",
                               **ev.ratio_bootstrap(*ev._per_date(loc, res["rows"], n_dates), stat),
                               "n_examples": int(np.isfinite(loc).sum())})
            if concept == "C1" and e.get("breadth_threshold") is not None:
                off = np.ones(targeted.shape, dtype=bool)
                off[np.arange(len(res["src"])), res["src"]] = False
                breadth_t = ((np.abs(targeted) > e["breadth_threshold"]) & off).sum(axis=1) / off.sum(axis=1)
                breadth_r = (((np.abs(random_mean) > e["breadth_threshold"]) & off[:, None, :]).sum(axis=2)
                             / off.sum(axis=1)[:, None]).mean(axis=1)
                extras.append({**tag, "measure": "C1 propagation breadth: targeted minus random direction",
                               **ev.ratio_bootstrap(*ev._per_date(breadth_t - breadth_r, res["rows"],
                                                                  n_dates), stat),
                               "n_examples": int(res["rows"].size),
                               "breadth_targeted": float(breadth_t.mean()),
                               "breadth_random": float(breadth_r.mean())})
        sums, counts = ev.h3a_arrays(contrasts, n_dates)
        b_stat, b_frac = ev.h3b_stat(t1[0], t1[1], alphas, n_dates)
        h3[(kind, seed)] = {
            "h3a": ev.h3a_stat(sums, counts) if counts.sum() > 0 else None,
            "h3a_date_level": ev.h3a_date_level_stat(sums, counts) if counts.sum() > 0 else None,
            "h3b": b_stat,
            "info": {"n_concepts_available": int((counts.sum(axis=1) > 0).sum()),
                     "h3a_empty_denominator_frac": ev.h3a_empty_denominator_frac(counts, stat),
                     "h3b_frac_expected_direction": b_frac}}
        if kind == "itransformer":
            # Final-layer negative control: a single-token change cannot reach other tokens.
            n_ex = min(200, n_dates)
            rows_nc, src_nc = np.arange(n_ex), np.arange(n_ex) % z.shape[1]
            direction = random_unit_directions(1, sae.d_in, [stat["seed"], seed, 99])
            _, deltas = iv.intervention_deltas(model, prep.windows(test[rows_nc]), src_nc,
                                               np.ones(n_ex), direction, [1.0],
                                               icfg["negative_control_site"], ctx.scale, ctx.device)
            worst = iv.max_offdiagonal(deltas, src_nc)
            neg.append({"model": kind, "seed": seed, "site": icfg["negative_control_site"],
                        "control": "final-block single-token off-diagonal", "max_abs_offdiag": worst,
                        "max_abs_self": float(np.abs(deltas).max()),
                        "tolerance": icfg["offdiag_tolerance"],
                        "passed": bool(worst <= icfg["offdiag_tolerance"])})
    pd.DataFrame(neg).to_csv(store.table("negative_controls.csv"), index=False)
    pd.DataFrame(summary).to_csv(store.table("intervention_summary.csv"), index=False)
    pd.DataFrame(cross).to_csv(store.table("cross_variable_effects.csv"), index=False)
    pd.DataFrame(extras).to_csv(store.table("intervention_contrasts.csv"), index=False)
    if not all(r["passed"] for r in neg):
        raise RuntimeError("A negative control failed; fix instrumentation before interpreting "
                           "propagation. See tables/negative_controls.csv.")

    # Confirmatory family of nine tests, primary seed, with Holm correction.
    def sae_key(kind: str, site_name: str, concept: str) -> str:
        return _entry_key(kind, primary, site_name, "sae", concept)

    def sae_stat(site_name: str, c: str):
        key = sae_key("itransformer", site_name, c)
        if key not in feature_cols:
            return None
        return ev.assoc_stat(feature_cols[key], proxies[c], masks[c], entries[key]["sign"], sel["min_obs"])

    def paired(key_a: str, key_b: str, c: str):
        if key_a not in feature_cols or key_b not in feature_cols:
            return None
        return ev.paired_assoc_stat(feature_cols[key_a], entries[key_a]["sign"], feature_cols[key_b],
                                    entries[key_b]["sign"], proxies[c], masks[c], sel["min_obs"])

    main = h3.get(("itransformer", primary), {})
    family = []
    for c in ("T1", "T2", "T3"):
        family.append(("H2a", f"{c} at {sel['temporal_primary_site']}", thr["rho_min"],
                       sae_stat(sel["temporal_primary_site"], c)))
    for c in ("C1", "C2"):
        family.append(("H2b", f"{c} at {sel['contextual_primary_site']}", thr["rho_min"],
                       sae_stat(sel["contextual_primary_site"], c)))
    for c in ("C1", "C2"):
        family.append(("H2c", f"{c}: block1.post_attention minus embedding", 0.0,
                       paired(sae_key("itransformer", "block1.post_attention", c),
                              sae_key("itransformer", "embedding", c), c)))
    family.append(("H3a", "targeted minus random-direction ablation effect", 0.0, main.get("h3a")))
    family.append(("H3b", "T1 steering response in the frozen direction", 0.0, main.get("h3b")))

    def evaluate_family(block: int) -> pd.DataFrame:
        tests = [{"hypothesis": h, "subtest": sub, "threshold": t, "block_length": block,
                  **ev.run_test(fn, n_dates, stat, block)} for h, sub, t, fn in family]
        return pd.DataFrame(ev.hypothesis_table(tests, thr["alpha_level"]))

    table = evaluate_family(stat["block_length"])
    table.to_csv(store.table("hypothesis_tests.csv"), index=False)
    pd.DataFrame(ev.summarize_hypotheses(table.to_dict("records"))
                 ).to_csv(store.table("hypothesis_summary.csv"), index=False)
    pd.concat([evaluate_family(b) for b in stat["sensitivity_block_lengths"]]
              ).to_csv(store.table("hypothesis_tests_block_sensitivity.csv"), index=False)

    # H3 for every model and seed (replications are descriptive), with the secondary
    # zero-filled date-level H3a statistic and coverage information.
    by_seed = []
    for (k, sd), d in h3.items():
        for name in ("h3a", "h3a_date_level", "h3b"):
            by_seed.append({"model": k, "seed": sd, "test": name, **d["info"],
                            **ev.run_test(d[name], n_dates, stat)})
    pd.DataFrame(by_seed).to_csv(store.table("h3_by_seed.csv"), index=False)

    # Mandatory secondary: SAE versus raw neurons, PCA, and the dense autoencoder under the
    # same validation selection rule, as paired differences on shared resamples.
    comparison = []
    for site_name in cfg["sites"]:
        for c in CONCEPTS:
            ks = sae_key("itransformer", site_name, c)
            for method in [m for m in sel["methods"] if m != "sae"]:
                kb = _entry_key("itransformer", primary, site_name, method, c)
                fn = paired(ks, kb, c)
                comparison.append({
                    "site": site_name, "concept": c, "baseline": method, "seed": primary,
                    "sae_n_coordinates": entries[ks]["n_coordinates"],
                    "sae_n_eligible": entries[ks]["n_eligible_coordinates"],
                    "baseline_n_coordinates": entries[kb]["n_coordinates"],
                    "baseline_n_eligible": entries[kb]["n_eligible_coordinates"],
                    "sae_oriented_rho": (results.get(ks) or {}).get("estimate"),
                    "baseline_oriented_rho": (results.get(kb) or {}).get("estimate"),
                    "statistic": "SAE oriented rho minus baseline oriented rho",
                    **ev.run_test(fn, n_dates, stat)})
    pd.DataFrame(comparison).to_csv(store.table("representation_comparison.csv"), index=False)

    # Mandatory secondary: iTransformer versus the attention-free MLP at analogous sites.
    mlp_rows = []
    for site_name in cfg["mlp_sites"]:
        for c in CONCEPTS:
            ka, kb = sae_key("itransformer", site_name, c), sae_key("mlp", site_name, c)
            mlp_rows.append({"site": site_name, "concept": c, "seed": primary,
                             "itransformer_oriented_rho": (results.get(ka) or {}).get("estimate"),
                             "mlp_oriented_rho": (results.get(kb) or {}).get("estimate"),
                             "statistic": "iTransformer oriented rho minus MLP oriented rho",
                             **ev.run_test(paired(ka, kb, c), n_dates, stat)})
    pd.DataFrame(mlp_rows).to_csv(store.table("mlp_comparison.csv"), index=False)

    # Secondary diagnostic: association after controlling for the other concept proxies.
    conditional = []
    for key, col in feature_cols.items():
        e = entries[key]
        if e["method"] != "sae":
            continue
        c = e["concept"]
        control_names = [t for t in ("T1", "T2", "T3") if t != c]
        score, cov = ev.partial_association(col, proxies[c], [proxies[t] for t in control_names],
                                            masks[c], sel["min_obs"])
        conditional.append({"model": e["model"], "seed": e["seed"], "site": e["site"], "concept": c,
                            "controls": "+".join(control_names),
                            "oriented_rho": (results.get(key) or {}).get("estimate"),
                            "oriented_partial_rho": e["sign"] * score, "coverage": cov})
    pd.DataFrame(conditional).to_csv(store.table("conditional_association.csv"), index=False)

    write_json(ctx.run_dir / "_stages" / "test.json",
               {"utc": utc_now(), "git_commit": env_info()["git_commit"],
                "manifest_sha256": sha256_file(
                    store.selection_dir() / "feature_selection_manifest.json")})
    print(table[["hypothesis", "subtest", "estimate", "ci_low", "ci_high", "p_raw", "p_holm",
                 "decision"]].to_string(index=False))
    print(f"H1 at {h1['site']}: supported = {h1['supported']}")


# --------------------------------------------------------------------------- report


def _md(frame: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns) + "\n"
    body = ""
    for row in frame.itertuples(index=False):
        body += "| " + " | ".join(f"{v:.5g}" if isinstance(v, float) else str(v) for v in row) + " |\n"
    return head + body


def stage_report(ctx: Ctx) -> None:
    """Collate the tables that exist into ``report.md``; nothing is invented."""
    t = ctx.run_dir / "tables"
    lines = [f"# Run report: {ctx.cfg['run_name']}", "",
             f"Generated {utc_now()}. Every number below is read from a table produced by an "
             "executed stage; stages that have not run are listed as not run.", ""]
    if ctx.smoke:
        lines += ["**SMOKE RUN ON SYNTHETIC DATA. NOT EVIDENCE. Do not cite any number below.**", ""]
    sections = [
        ("Data audit", "data_audit.csv", None),
        ("Forecast metrics (train and validation)", "forecast_metrics.csv", None),
        ("Forecast metrics (test)", "forecast_metrics_test.csv", None),
        ("Sparse autoencoder metrics (validation)", "sae_metrics.csv",
         lambda d: d[(d.split == "val") & (d.method != "pca")]),
        ("Sparse autoencoder metrics (test)", "sae_metrics_test.csv", lambda d: d[d.method != "pca"]),
        ("Confirmatory hypothesis tests", "hypothesis_tests.csv", None),
        ("Hypothesis summary", "hypothesis_summary.csv", None),
        ("SAE versus alternative representations (secondary)", "representation_comparison.csv", None),
        ("iTransformer versus attention-free MLP (secondary)", "mlp_comparison.csv", None),
        ("Negative controls", "negative_controls.csv", None),
    ]
    for title, name, view in sections:
        lines += [f"## {title}", ""]
        if (t / name).exists():
            frame = pd.read_csv(t / name)
            lines += [_md(view(frame) if view else frame), f"Source: `tables/{name}`", ""]
        else:
            lines += ["Not run.", ""]
    for name in ("forecast_readiness.json", "test/h1_decision.json"):
        if (ctx.run_dir / name).exists():
            lines += [f"## {name}", "", "```json",
                      yaml.safe_dump(read_json(ctx.run_dir / name), sort_keys=False).strip(), "```", ""]
    (ctx.run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: wrote {ctx.run_dir / 'report.md'}")


# --------------------------------------------------------------------------- entry point


def main() -> None:
    """Parse arguments and run one stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True,
                        choices=["smoke", "prepare", "forecast", "extract", "sae", "select", "test",
                                 "report", "approve"])
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--gate", choices=["protocol", "forecast", "manifest"])
    parser.add_argument("--approved-by")
    args = parser.parse_args()
    ctx = Ctx(load_config(args.config), args.config)
    if args.stage == "smoke":
        if not ctx.smoke:
            raise GateError("The smoke stage requires a config with smoke: true.")
        for stage in (stage_prepare, stage_forecast, stage_extract, stage_sae, stage_select):
            stage(ctx)
        stage_test(ctx, unlock=True)
        stage_report(ctx)
    elif args.stage == "approve":
        if not args.gate or not args.approved_by:
            raise GateError("--stage approve requires --gate and --approved-by.")
        stage_approve(ctx, args.gate, args.approved_by)
    elif args.stage == "test":
        stage_test(ctx, args.unlock_test)
    else:
        {"prepare": stage_prepare, "forecast": stage_forecast, "extract": stage_extract,
         "sae": stage_sae, "select": stage_select, "report": stage_report}[args.stage](ctx)


if __name__ == "__main__":
    main()
