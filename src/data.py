"""Dataset preparation: Fama-French 49 industry parsing, splits, windows, scaling.

All returns are stored as decimals (0.01 = one percent). Targets and concept
proxies are computed from raw decimal returns; only model inputs are scaled.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.utils import sha256_file, utc_now, write_json

INDUSTRIES_49: list[str] = [
    "Agric", "Food", "Soda", "Beer", "Smoke", "Toys", "Fun", "Books", "Hshld", "Clths",
    "Hlth", "MedEq", "Drugs", "Chems", "Rubbr", "Txtls", "BldMt", "Cnstr", "Steel", "FabPr",
    "Mach", "ElcEq", "Autos", "Aero", "Ships", "Guns", "Gold", "Mines", "Coal", "Oil",
    "Util", "Telcm", "PerSv", "BusSv", "Hardw", "Softw", "Chips", "LabEq", "Paper", "Boxes",
    "Trans", "Whlsl", "Rtail", "Meals", "Banks", "Insur", "RlEst", "Fin", "Other",
]

_ROW = re.compile(r"^\s*\d{8}\s*,")


class DataError(RuntimeError):
    """Raised when the source data violate a stated assumption."""


def download_raw(url: str, raw_dir: str | Path) -> Path:
    """Download the original ZIP once and record its hash and retrieval date.

    Args:
        url: Source URL of the daily 49-industry ZIP.
        raw_dir: Directory for the immutable raw file.

    Returns:
        Path to the saved ZIP. An existing file is never overwritten.
    """
    import requests

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / url.rsplit("/", 1)[-1]
    if target.exists():
        return target
    response = requests.get(url, timeout=120, headers={"User-Agent": "python-requests"})
    response.raise_for_status()
    target.write_bytes(response.content)
    write_json(
        raw_dir / (target.name + ".provenance.json"),
        {"url": url, "sha256": sha256_file(target), "retrieved_utc": utc_now(),
         "bytes": len(response.content)},
    )
    return target


def parse_french_text(text: str, sentinels: list[float]) -> tuple[pd.DataFrame, str]:
    """Parse the daily value-weighted block of a French-library CSV.

    Args:
        text: Full text of the CSV inside the ZIP.
        sentinels: Missing-value codes in percent units (for example -99.99).

    Returns:
        A tuple of (decimal returns indexed by date with NaN for missing,
        the file preamble that records the dataset vintage).

    Raises:
        DataError: If the block, header, or dates are not as expected.
    """
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        low = line.lower()
        if "value weighted" in low and "equal" not in low and "daily" in low:
            start = i
            break
    if start is None:
        raise DataError("Daily value-weighted section header not found.")
    header_idx = start + 1
    while header_idx < len(lines) and not lines[header_idx].strip():
        header_idx += 1
    columns = [c.strip() for c in lines[header_idx].split(",")][1:]
    rows: list[str] = []
    for line in lines[header_idx + 1:]:
        if not _ROW.match(line):
            break
        rows.append(line)
    if not rows:
        raise DataError("No daily records found in the value-weighted section.")
    frame = pd.read_csv(io.StringIO("\n".join(rows)), header=None)
    if frame.shape[1] != len(columns) + 1:
        raise DataError(f"Expected {len(columns) + 1} columns, found {frame.shape[1]}.")
    dates = pd.to_datetime(frame.iloc[:, 0].astype(str), format="%Y%m%d")
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    missing = np.zeros_like(values, dtype=bool)
    for code in sentinels:
        missing |= np.isclose(values, code, atol=1e-6)
    values = values / 100.0  # percent to decimal, exactly once
    values[missing] = np.nan
    out = pd.DataFrame(values, index=pd.DatetimeIndex(dates, name="date"), columns=columns)
    out = out.sort_index()
    if out.index.has_duplicates:
        raise DataError("Duplicate dates in the value-weighted section.")
    if len(set(columns)) != 49 or len(columns) != 49:
        raise DataError(f"Expected 49 unique industry labels, found {len(set(columns))}.")
    return out, "\n".join(lines[:start]).strip()


def parse_french_zip(path: str | Path, sentinels: list[float]) -> tuple[pd.DataFrame, str]:
    """Parse the single CSV inside the French-library ZIP (see parse_french_text)."""
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith((".csv", ".txt"))]
        if len(names) != 1:
            raise DataError(f"Expected exactly one data file in the ZIP, found {names}.")
        text = archive.read(names[0]).decode("latin-1")
    return parse_french_text(text, sentinels)


def make_synthetic(cfg: dict[str, Any], groups: dict[str, list[str]]) -> pd.DataFrame:
    """Generate deterministic synthetic returns for smoke tests only.

    Returns follow a market factor and group factors with persistent
    log-volatility plus idiosyncratic noise. Not used as evidence.

    Args:
        cfg: The ``data.synthetic`` configuration block.
        groups: Industry group mapping, used to add group factors.

    Returns:
        Decimal returns indexed by business day with the 49 industry names.
    """
    rng = np.random.default_rng(cfg["seed"])
    n_days, n = cfg["n_days"], len(INDUSTRIES_49)
    dates = pd.bdate_range(cfg["start"], periods=n_days, name="date")

    def vol_path(scale: float) -> np.ndarray:
        log_v = np.zeros(n_days)
        for t in range(1, n_days):
            log_v[t] = 0.97 * log_v[t - 1] + 0.15 * rng.standard_normal()
        return scale * np.exp(log_v)

    market = vol_path(0.008) * rng.standard_normal(n_days)
    beta = rng.uniform(0.6, 1.4, size=n)
    returns = np.outer(market, beta)
    for members in groups.values():
        factor = vol_path(0.006) * rng.standard_normal(n_days)
        for name in members:
            returns[:, INDUSTRIES_49.index(name)] += factor
    for i in range(n):
        returns[:, i] += vol_path(0.007) * rng.standard_normal(n_days)
    return pd.DataFrame(returns, index=dates, columns=INDUSTRIES_49)


@dataclass
class Prepared:
    """Prepared dataset.

    Attributes:
        returns: Raw decimal returns, shape [T, N], NaN for missing.
        dates: Trading dates, shape [T].
        industries: Ordered industry labels, length N.
        targets: Five-day RMS return targets in decimal units, shape [T, N].
        origins: Mapping from split name to forecast-origin row indices.
        mean: Training-only per-industry input mean, shape [N].
        std: Training-only per-industry input standard deviation, shape [N].
        lookback: Input window length.
        horizon: Target horizon in trading days.
    """

    returns: np.ndarray
    dates: np.ndarray
    industries: list[str]
    targets: np.ndarray
    origins: dict[str, np.ndarray]
    mean: np.ndarray
    std: np.ndarray
    lookback: int
    horizon: int

    def scaled(self) -> np.ndarray:
        """Return inputs standardised with the fixed training-only scaler."""
        return ((self.returns - self.mean) / (self.std + 1e-8)).astype(np.float32)

    def windows(self, idx: np.ndarray) -> torch.Tensor:
        """Return scaled input windows of shape [len(idx), lookback, N]."""
        scaled = torch.from_numpy(self.scaled())
        view = scaled.unfold(0, self.lookback, 1)  # [T-L+1, N, L]
        rows = torch.as_tensor(idx, dtype=torch.long) - (self.lookback - 1)
        return view[rows].permute(0, 2, 1).contiguous()


def compute_targets(returns: np.ndarray, horizon: int) -> np.ndarray:
    """Compute Y[t, i] = sqrt(mean(r[t+1:t+1+horizon, i] ** 2)).

    Args:
        returns: Raw decimal returns, shape [T, N].
        horizon: Number of future trading days.

    Returns:
        Targets of shape [T, N]; NaN where the future window is incomplete
        or contains a missing return.
    """
    t_len = returns.shape[0]
    out = np.full_like(returns, np.nan, dtype=np.float64)
    for t in range(t_len - horizon):
        out[t] = np.sqrt(np.mean(returns[t + 1:t + 1 + horizon] ** 2, axis=0))
    return out


def compute_relative_targets(returns: np.ndarray, horizon: int, eps: float = 1e-8) -> np.ndarray:
    """Relative log volatility: V[t, i] - mean_j V[t, j], V = log(RMS of next ``horizon`` returns + eps).

    Args:
        returns: Raw decimal returns, shape [T, N].
        horizon: Number of future trading days.
        eps: Additive constant inside the logarithm.

    Returns:
        Targets of shape [T, N] that sum to zero across industries on every
        date; a row is NaN if the future window is incomplete or any industry
        has a missing return in it.
    """
    log_vol = np.log(compute_targets(returns, horizon) + eps)
    out = log_vol - log_vol.mean(axis=1, keepdims=True)
    return out


def make_factor_panel(cfg: dict[str, Any], industries: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Simulate returns with known log-volatility structure (positive control, not evidence).

    r[t, i] = exp(base + load * f[t] + g[t, i]) * e[t, i], where f is a common
    AR(1) log-volatility factor, g are idiosyncratic AR(1) factors, and e is
    standard normal noise. ``load = 0`` removes the common factor.

    Args:
        cfg: Keys ``n_days``, ``seed``, ``base_log_vol``, ``common_load``,
            ``common_phi``, ``common_sd``, ``idio_phi``, ``idio_sd``, ``start``.
        industries: Column labels.

    Returns:
        A tuple of (decimal returns indexed by business day, the common
        log-volatility component ``load * f`` on the same index).
    """
    rng = np.random.default_rng(cfg["seed"])
    n_days, n = int(cfg["n_days"]), len(industries)

    def ar1(phi: float, sd: float, size: tuple[int, ...]) -> np.ndarray:
        innov = rng.standard_normal(size) * sd * np.sqrt(1.0 - phi ** 2)
        path = np.empty(size)
        path[0] = rng.standard_normal(size[1:]) * sd
        for t in range(1, size[0]):
            path[t] = phi * path[t - 1] + innov[t]
        return path

    f = ar1(cfg["common_phi"], cfg["common_sd"], (n_days,))
    g = ar1(cfg["idio_phi"], cfg["idio_sd"], (n_days, n))
    log_vol = cfg["base_log_vol"] + cfg["common_load"] * f[:, None] + g
    returns = np.exp(log_vol) * rng.standard_normal((n_days, n))
    dates = pd.bdate_range(cfg["start"], periods=n_days, name="date")
    return (pd.DataFrame(returns, index=dates, columns=industries),
            pd.Series(cfg["common_load"] * f, index=dates))


def split_of_dates(dates: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Label each date with its split ("train", "val", "test") or ""."""
    d = pd.DatetimeIndex(dates)
    start, end = pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"])
    train_end, val_end = pd.Timestamp(cfg["train_end"]), pd.Timestamp(cfg["val_end"])
    labels = np.full(len(d), "", dtype=object)
    labels[(d >= start) & (d <= train_end)] = "train"
    labels[(d > train_end) & (d <= val_end)] = "val"
    labels[(d > val_end) & (d <= end)] = "test"
    return labels


def assign_origins(
    returns: np.ndarray, dates: np.ndarray, cfg: dict[str, Any]
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Assign forecast origins to splits with leakage-safe rules.

    An origin t is kept in a split only if t and all target days
    t+1..t+horizon lie in that split, the lookback window exists, and neither
    the input window nor the target contains a missing value in any variate.
    Validation and test inputs may reach back into earlier splits.

    Args:
        returns: Raw decimal returns restricted to the study period.
        dates: Matching trading dates.
        cfg: The ``data`` configuration block.

    Returns:
        A tuple of (origins per split, audit rows with kept and dropped counts).
    """
    lookback, horizon = cfg["lookback"], cfg["horizon"]
    labels = split_of_dates(dates, cfg)
    t_len = len(dates)
    row_nan = np.isnan(returns).any(axis=1)
    nan_cum = np.concatenate([[0], np.cumsum(row_nan)])
    origins: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    dropped = {s: {"insufficient_history": 0, "no_future_data": 0,
                   "target_crosses_boundary": 0, "missing_input": 0, "missing_target": 0}
               for s in origins}
    for t in range(t_len):
        split = labels[t]
        if split == "":
            continue
        if t - (lookback - 1) < 0:
            dropped[split]["insufficient_history"] += 1
        elif t + horizon >= t_len:
            dropped[split]["no_future_data"] += 1
        elif not np.all(labels[t + 1:t + 1 + horizon] == split):
            dropped[split]["target_crosses_boundary"] += 1
        elif nan_cum[t + 1] - nan_cum[t - lookback + 1] > 0:
            dropped[split]["missing_input"] += 1
        elif nan_cum[t + 1 + horizon] - nan_cum[t + 1] > 0:
            dropped[split]["missing_target"] += 1
        else:
            origins[split].append(t)
    audit = []
    for split, idx in origins.items():
        missing = dropped[split]["missing_input"] + dropped[split]["missing_target"]
        candidates = len(idx) + missing
        audit.append({
            "split": split,
            "n_origins": len(idx),
            "first_origin": str(dates[idx[0]])[:10] if idx else None,
            "last_origin": str(dates[idx[-1]])[:10] if idx else None,
            "last_target_end": str(dates[idx[-1] + horizon])[:10] if idx else None,
            **{f"dropped_{k}": v for k, v in dropped[split].items()},
            "missing_window_loss_frac": missing / candidates if candidates else 0.0,
        })
    return {s: np.asarray(v, dtype=np.int64) for s, v in origins.items()}, audit


def prepare(cfg: dict[str, Any], groups: dict[str, list[str]], out_dir: str | Path) -> dict[str, Any]:
    """Build the prepared dataset and write it with an audit record.

    Args:
        cfg: The ``data`` configuration block.
        groups: Industry group mapping (validated against the header).
        out_dir: Output directory for ``prepared.npz`` and ``data_audit.json``.

    Returns:
        The audit dictionary (also written to disk).

    Raises:
        DataError: If labels are wrong or more than the permitted fraction of
            windows is lost to missing data.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, Any] = {"source": cfg["source"]}
    factor = None
    if cfg["source"] == "synthetic":
        frame = make_synthetic(cfg["synthetic"], groups)
        provenance["note"] = "SYNTHETIC SMOKE DATA, NOT EVIDENCE"
    elif cfg["source"] == "factor_panel":
        frame, factor = make_factor_panel(cfg["factor_panel"], INDUSTRIES_49)
        provenance["note"] = "SIMULATED POSITIVE-CONTROL DATA, NOT EVIDENCE ABOUT MARKETS"
    elif cfg["source"] == "french49":
        raw = download_raw(cfg["url"], cfg["raw_dir"])
        frame, preamble = parse_french_zip(raw, cfg["missing_sentinels"])
        provenance.update({"raw_file": str(raw), "raw_sha256": sha256_file(raw),
                           "vintage_preamble": preamble})
    else:
        raise DataError(f"Unknown data source: {cfg['source']}")

    if list(frame.columns) != INDUSTRIES_49:
        raise DataError(f"Industry labels differ from the expected 49: {list(frame.columns)}")
    for name, members in groups.items():
        unknown = [m for m in members if m not in frame.columns]
        if unknown:
            raise DataError(f"Group {name} has labels absent from the header: {unknown}")

    frame = frame.loc[cfg["start"]:cfg["end"]]
    returns = frame.to_numpy(dtype=np.float64)
    dates = frame.index.to_numpy().astype("datetime64[D]")
    origins, audit_rows = assign_origins(returns, dates, cfg)
    labels = split_of_dates(dates, cfg)
    train_rows = returns[labels == "train"]
    scaling = cfg.get("input_scaling", "per_industry")
    if scaling == "per_industry":
        mean, std = np.nanmean(train_rows, axis=0), np.nanstd(train_rows, axis=0)
    elif scaling == "pooled":  # one scale for all industries, so volatility levels stay visible
        mean = np.full(returns.shape[1], np.nanmean(train_rows))
        std = np.full(returns.shape[1], np.nanstd(train_rows))
    else:
        raise DataError(f"Unknown input scaling: {scaling}")
    target_kind = cfg.get("target", "rms")
    if target_kind == "rms":
        targets = compute_targets(returns, cfg["horizon"])
    elif target_kind == "relative_log_vol":
        targets = compute_relative_targets(returns, cfg["horizon"])
    else:
        raise DataError(f"Unknown target kind: {target_kind}")
    extra = {}
    if factor is not None:
        extra["common_factor"] = factor.loc[cfg["start"]:cfg["end"]].to_numpy(dtype=np.float64)

    np.savez_compressed(
        out_dir / "prepared.npz", returns=returns, dates=dates.astype("datetime64[D]").astype(str),
        industries=np.array(frame.columns, dtype=str), targets=targets, mean=mean, std=std,
        lookback=cfg["lookback"], horizon=cfg["horizon"],
        **{f"origins_{s}": v for s, v in origins.items()}, **extra,
    )
    worst = max(r["missing_window_loss_frac"] for r in audit_rows)
    audit = {
        "provenance": provenance,
        "n_dates": int(len(dates)), "first_date": str(dates[0]), "last_date": str(dates[-1]),
        "n_industries": int(returns.shape[1]),
        "n_missing_returns": int(np.isnan(returns).sum()),
        "units": ("returns in decimal (percent / 100, converted once); target = RMS of next "
                  "five daily decimal returns") if target_kind == "rms" else
                 (f"returns in decimal; target = log RMS of the next {cfg['horizon']} daily returns "
                  "minus its cross-sectional mean"),
        "target_kind": target_kind,
        "splits": audit_rows,
        "groups": groups,
        "scaler": ("per-industry mean and standard deviation over training dates only"
                   if scaling == "per_industry" else
                   "one pooled mean and standard deviation over all industries and training dates"),
        "prepared_sha256": sha256_file(out_dir / "prepared.npz"),
        "pause_required": bool(worst > cfg["max_window_loss_frac"]),
    }
    write_json(out_dir / "data_audit.json", audit)
    if audit["pause_required"]:
        raise DataError(
            f"{worst:.1%} of windows lost to missing data in one split exceeds the "
            f"{cfg['max_window_loss_frac']:.0%} limit; review before changing policy."
        )
    return audit


def load_prepared(out_dir: str | Path) -> Prepared:
    """Load a prepared dataset written by :func:`prepare`."""
    z = np.load(Path(out_dir) / "prepared.npz", allow_pickle=False)
    return Prepared(
        returns=z["returns"], dates=z["dates"].astype("datetime64[D]"),
        industries=[str(x) for x in z["industries"]], targets=z["targets"],
        origins={s: z[f"origins_{s}"] for s in ("train", "val", "test")},
        mean=z["mean"], std=z["std"], lookback=int(z["lookback"]), horizon=int(z["horizon"]),
    )
