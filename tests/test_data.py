"""Dataset parsing, windowing, split, and scaler tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import (INDUSTRIES_49, DataError, assign_origins, compute_targets,
                      parse_french_text, split_of_dates)

HEADER = "," + ",".join(f"{n:<5}" for n in INDUSTRIES_49)


def _block(rows: list[tuple[str, list[float]]]) -> str:
    return "\n".join(f"{d}," + ",".join(f"{v:8.2f}" for v in vals) for d, vals in rows)


def _file(vw: str, ew: str) -> str:
    return ("This file was created using the 202610 CRSP database.\n"
            "Missing data are indicated by -99.99 or -999.\n\n"
            "  Average Value Weighted Returns -- Daily\n" + HEADER + "\n" + vw + "\n\n"
            "  Average Equal Weighted Returns -- Daily\n" + HEADER + "\n" + ew + "\n")


def test_parse_value_weighted_block_only():
    vw = _block([("19900102", [1.0] * 49), ("19900103", [2.0] * 48 + [-99.99]),
                 ("19900104", [-999.0] + [0.5] * 48)])
    ew = _block([("19900102", [7.0] * 49), ("19900103", [7.0] * 49)])
    frame, preamble = parse_french_text(_file(vw, ew), [-99.99, -999])
    assert list(frame.columns) == INDUSTRIES_49          # whitespace stripped, order kept
    assert frame.shape == (3, 49)                         # stops at the equal-weighted block
    assert np.isclose(frame.iloc[0, 0], 0.01)             # percent to decimal exactly once
    assert not np.isclose(frame.to_numpy()[np.isfinite(frame.to_numpy())], 0.07).any()
    assert np.isnan(frame.iloc[1, 48]) and np.isnan(frame.iloc[2, 0])  # sentinels before conversion
    assert frame.index.is_monotonic_increasing and not frame.index.has_duplicates
    assert "202610" in preamble


def test_parse_rejects_duplicate_dates_and_wrong_labels():
    dup = _block([("19900102", [1.0] * 49), ("19900102", [1.0] * 49)])
    with pytest.raises(DataError):
        parse_french_text(_file(dup, dup), [-99.99, -999])
    bad = _file(_block([("19900102", [1.0] * 49)]), "").replace("Agric", "Food ", 1)
    with pytest.raises(DataError):
        parse_french_text(bad, [-99.99, -999])


def test_targets_use_exactly_five_future_rows():
    returns = np.arange(1, 41, dtype=float)[:, None] * np.ones((1, 2))
    y = compute_targets(returns, 5)
    t = 10
    assert np.isclose(y[t, 0], np.sqrt(np.mean(returns[t + 1:t + 6, 0] ** 2)))
    assert np.isclose(y[t, 0], np.sqrt(np.mean(np.array([12, 13, 14, 15, 16.0]) ** 2)))
    assert np.isnan(y[-5:]).all() and np.isfinite(y[-6]).all()


CFG = {"start": "2020-01-01", "train_end": "2020-06-30", "val_end": "2020-09-30",
       "end": "2020-12-31", "lookback": 60, "horizon": 5}


def _toy():
    dates = pd.bdate_range("2020-01-01", "2020-12-31").to_numpy().astype("datetime64[D]")
    return np.random.default_rng(0).normal(size=(len(dates), 3)) * 0.01, dates


def test_no_target_crosses_a_split_boundary():
    returns, dates = _toy()
    origins, audit = assign_origins(returns, dates, CFG)
    labels = split_of_dates(dates, CFG)
    for split, idx in origins.items():
        assert len(idx) > 0
        for t in idx:
            assert (labels[t:t + 6] == split).all()       # origin and five target days
            assert t - 59 >= 0
    assert all(r["dropped_target_crosses_boundary"] == 5 for r in audit if r["split"] != "test")
    train_last = origins["train"][-1]
    assert labels[train_last + 5] == "train" and labels[train_last + 6] == "val"
    # validation inputs may reach back into training history
    assert labels[origins["val"][0] - 59] == "train"


def test_missing_values_drop_windows_without_filling():
    returns, dates = _toy()
    returns[100, 1] = np.nan
    origins, audit = assign_origins(returns, dates, CFG)
    kept = np.concatenate(list(origins.values()))
    for t in kept:
        assert np.isfinite(returns[t - 59:t + 6]).all()
    # 65 origins touch the missing value (5 through the target, 60 through the input window);
    # 5 of them are already dropped because their target crosses the train/validation boundary.
    assert sum(r["dropped_missing_input"] + r["dropped_missing_target"] for r in audit) == 60


def test_windows_and_training_only_scaler(prep):
    idx = prep.origins["val"][:4]
    x = prep.windows(idx).numpy()
    assert x.shape == (4, 60, 49)
    expected = (prep.returns[idx[0] - 59:idx[0] + 1] - prep.mean) / (prep.std + 1e-8)
    assert np.allclose(x[0], expected, atol=1e-5)
    last_train_date_row = prep.origins["train"][-1] + prep.horizon
    assert np.allclose(prep.mean, prep.returns[:last_train_date_row + 1].mean(axis=0))
