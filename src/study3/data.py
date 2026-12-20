"""Dataset preparation for Study 3: correlation target and regime simulations.

The prepared file has the layout of ``src.data.prepare`` so that
``src.data.load_prepared`` and the Study 2 training code read it unchanged.
The configuration's ``end`` equals ``val_end``: no test split exists in a
Study 3 dataset, and the spent 2021 to 2025 period is never loaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import (INDUSTRIES_49, DataError, assign_origins, download_raw, parse_french_zip,
                      split_of_dates)
from src.study3.concepts import compute_proxies
from src.study3.targets import mean_future_corr
from src.utils import sha256_file, write_json


def make_regime_panel(cfg: dict[str, Any], industries: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate returns with a two-state common loading and invariant marginals.

        r[t, i] = scale * (a(s_t) f_t + sqrt(1 - a(s_t)^2) e[t, i])

    with independent standard normal f and e, and a two-state Markov chain s
    that is independent of them. Every marginal is N(0, scale^2) in both
    states; the pairwise correlation is a(s_t)^2. Setting both loadings to zero
    gives the independent negative control (the state is then a placebo).

    Args:
        cfg: ``seed``, ``n_days``, ``start``, ``scale``, ``loadings`` (two
            values), ``p_switch`` (two values: P(0 to 1), P(1 to 0)).
        industries: Column labels.

    Returns:
        The return frame and the state series (0 or 1).
    """
    rng = np.random.default_rng(cfg["seed"])
    n_days, n = int(cfg["n_days"]), len(industries)
    p01, p10 = cfg["p_switch"]
    state = np.empty(n_days, dtype=np.int64)
    state[0] = rng.random() < p01 / (p01 + p10)
    draws = rng.random(n_days)
    for t in range(1, n_days):
        flip = draws[t] < (p01 if state[t - 1] == 0 else p10)
        state[t] = 1 - state[t - 1] if flip else state[t - 1]
    a = np.asarray(cfg["loadings"], dtype=np.float64)[state][:, None]
    if (a ** 2 >= 1).any():
        raise DataError("Loadings must be below one in absolute value.")
    f = rng.standard_normal((n_days, 1))
    e = rng.standard_normal((n_days, n))
    returns = cfg["scale"] * (a * f + np.sqrt(1 - a ** 2) * e)
    dates = pd.bdate_range(cfg["start"], periods=n_days, name="date")
    return pd.DataFrame(returns, index=dates, columns=industries), pd.Series(state, index=dates)


def prepare(cfg: dict[str, Any], concept_cfg: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """Build the Study 3 dataset, targets, and concept proxies.

    An origin is kept only if the Study 2 boundary rules hold (complete
    60-day input, all target dates in the same split, no missing return) and
    the target and all five proxies are defined at that origin. Dropped
    origins are counted; nothing is filled.

    Args:
        cfg: The ``data`` block.
        concept_cfg: The ``concepts`` block.
        out_dir: Output directory.

    Returns:
        The audit dictionary (also written to ``data_audit.json``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if pd.Timestamp(cfg["end"]) != pd.Timestamp(cfg["val_end"]):
        raise DataError("Study 3 datasets end at val_end; no test split is prepared.")
    provenance: dict[str, Any] = {"source": cfg["source"]}
    state = None
    if cfg["source"] == "regime_panel":
        frame, state = make_regime_panel(cfg["regime_panel"], INDUSTRIES_49)
        provenance["note"] = "SIMULATED CONTROL DATA, NOT EVIDENCE ABOUT MARKETS"
    elif cfg["source"] == "french49":
        raw = download_raw(cfg["url"], cfg["raw_dir"])
        frame, preamble = parse_french_zip(raw, cfg["missing_sentinels"])
        provenance.update({"raw_file": str(raw), "raw_sha256": sha256_file(raw),
                           "vintage_preamble": preamble})
    else:
        raise DataError(f"Unknown data source: {cfg['source']}")
    if list(frame.columns) != INDUSTRIES_49:
        raise DataError("Industry labels differ from the expected 49.")
    frame = frame.loc[cfg["start"]:cfg["end"]]
    returns = frame.to_numpy(dtype=np.float64)
    dates = frame.index.to_numpy().astype("datetime64[D]")
    origins, audit_rows = assign_origins(returns, dates, cfg)
    target_kind = cfg.get("target", "mean_future_corr")
    targets = mean_future_corr(returns, cfg["horizon"])
    if target_kind == "relative_mean_future_corr":  # decision D3: cross-sectional mean removed
        targets = targets - targets.mean(axis=1, keepdims=True)
    elif target_kind != "mean_future_corr":
        raise DataError(f"Unknown target kind: {target_kind}")
    proxies = compute_proxies(returns, concept_cfg)
    if state is not None:
        proxies["TRUE_STATE"] = np.repeat(
            state.loc[cfg["start"]:cfg["end"]].to_numpy(dtype=np.float64)[:, None], returns.shape[1], axis=1)
    defined = np.isfinite(targets).all(axis=1)
    for values in proxies.values():
        defined &= np.isfinite(values).all(axis=1)
    for row in audit_rows:
        idx = origins[row["split"]]
        keep = defined[idx]
        row["dropped_undefined_target_or_proxy"] = int((~keep).sum())
        row["undefined_loss_frac"] = float((~keep).mean()) if len(idx) else 0.0
        origins[row["split"]] = idx[keep]
        row["n_origins"] = int(keep.sum())
    if len(origins["test"]):
        raise DataError("A Study 3 dataset must not contain test origins.")
    labels = split_of_dates(dates, cfg)
    train_rows = returns[labels == "train"]
    mean = np.full(returns.shape[1], np.nanmean(train_rows))
    std = np.full(returns.shape[1], np.nanstd(train_rows))
    np.savez_compressed(
        out_dir / "prepared.npz", returns=returns, dates=dates.astype(str),
        industries=np.array(frame.columns, dtype=str), targets=targets, mean=mean, std=std,
        lookback=cfg["lookback"], horizon=cfg["horizon"],
        **{f"origins_{s}": v for s, v in origins.items()})
    np.savez_compressed(out_dir / "concepts.npz", **proxies)
    worst = max(r["missing_window_loss_frac"] + r["undefined_loss_frac"] for r in audit_rows)
    tr = origins["train"]
    audit = {
        "provenance": provenance, "n_dates": int(len(dates)), "first_date": str(dates[0]),
        "last_date": str(dates[-1]), "n_industries": int(returns.shape[1]),
        "n_missing_returns": int(np.isnan(returns).sum()),
        "target_kind": target_kind,
        "units": (f"returns in decimal; target = mean Pearson correlation with the other industries "
                  f"over the next {cfg['horizon']} trading days (correlation units)"
                  + ("; minus its cross-sectional mean on each date"
                     if target_kind == "relative_mean_future_corr" else "")),
        "scaler": "one pooled mean and standard deviation over all industries and training dates",
        "target_train_mean": float(targets[tr].mean()), "target_train_sd": float(targets[tr].std()),
        "target_train_min": float(targets[tr].min()), "target_train_max": float(targets[tr].max()),
        "splits": audit_rows, "prepared_sha256": sha256_file(out_dir / "prepared.npz"),
        "pause_required": bool(worst > cfg["max_window_loss_frac"]),
    }
    write_json(out_dir / "data_audit.json", audit)
    if audit["pause_required"]:
        raise DataError(f"{worst:.1%} of windows lost in one split exceeds the "
                        f"{cfg['max_window_loss_frac']:.0%} limit; review before changing policy.")
    return audit
