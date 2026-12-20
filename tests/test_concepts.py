"""Concept proxy formulas on hand-constructed series."""

from __future__ import annotations

import numpy as np

from src.concepts import (CONCEPT_LABELS, CONCEPTS, EXPLORATORY, compute_proxies, cross_proxies,
                          group_index, trailing_compound, trailing_corr, trailing_max_abs,
                          trailing_rms, vol_acceleration)

CFG = {"long_window": 20, "momentum_window": 20, "short_window": 5, "corr_window": 60, "eps": 1e-8}


def test_temporal_proxies_match_definitions_and_ignore_the_future():
    rng = np.random.default_rng(1)
    r = rng.normal(size=(100, 4)) * 0.01
    names = ["a", "b", "c", "d"]
    proxies, _ = compute_proxies(r, names, {"g": ["a", "b"]}, CFG)
    t = 70
    r20 = np.sqrt(np.mean(r[t - 19:t + 1, 0] ** 2))
    assert np.isclose(proxies["T1"][t, 0], r20)
    assert np.isclose(proxies["T2"][t, 0], np.prod(1.0 + r[t - 19:t + 1, 0]) - 1.0)
    assert (proxies["T2"][19:] < 0).any() and (proxies["T2"][19:] > 0).any()   # signed
    assert np.isclose(proxies["T3"][t, 0], np.abs(r[t - 4:t + 1, 0]).max())
    changed = r.copy()
    changed[t + 1:] = 99.0                                   # alter only the future
    again, _ = compute_proxies(changed, names, {"g": ["a", "b"]}, CFG)
    for name in proxies:
        assert np.allclose(proxies[name][:t + 1], again[name][:t + 1], equal_nan=True)
    assert np.isnan(trailing_rms(r, 20)[:19]).all() and np.isnan(trailing_max_abs(r, 5)[:4]).all()


def test_known_correlations_groups_and_no_self_correlation():
    rng = np.random.default_rng(2)
    base = rng.normal(size=60)
    noise = rng.normal(size=60)
    r = np.column_stack([base, base * 2.0, -base, noise])   # a,b perfectly +, c perfectly -
    rho = trailing_corr(r, 60)
    assert np.isclose(rho[59, 0, 1], 1.0, atol=1e-6) and np.isclose(rho[59, 0, 2], -1.0, atol=1e-6)
    ids = group_index(["a", "b", "c", "d"], {"g": ["a", "b"]})
    assert ids.tolist() == [0, 0, -1, -1]
    c1, c2 = cross_proxies(rho, ids)
    expect_c1 = (rho[59, 0, 1] + rho[59, 0, 2] + rho[59, 0, 3]) / 3    # self excluded
    assert np.isclose(c1[59, 0], expect_c1, atol=1e-6)
    assert np.isclose(c2[59, 0], rho[59, 0, 1] - (rho[59, 0, 2] + rho[59, 0, 3]) / 2, atol=1e-6)
    assert np.isnan(c2[59, 2]) and np.isnan(c2[59, 3])      # ungrouped tokens are never imputed


def test_constant_series_marks_proxies_missing_not_zero():
    rng = np.random.default_rng(3)
    r = rng.normal(size=(60, 4))
    r[:, 3] = 0.5
    rho = trailing_corr(r, 60)
    c1, c2 = cross_proxies(rho, group_index(["a", "b", "c", "d"], {"g": ["a", "b"]}))
    assert np.isnan(rho[59, 0, 3])
    assert np.isnan(c1[59]).all() and np.isnan(c2[59, 0])


def test_momentum_is_compounded_signed_and_origin_inclusive():
    zeros = np.zeros((25, 1))
    assert np.allclose(trailing_compound(zeros, 20)[19:], 0.0)
    up, down = np.full((20, 1), 0.01), np.full((20, 1), -0.01)
    assert np.isclose(trailing_compound(up, 20)[19, 0], 1.01 ** 20 - 1)
    assert np.isclose(trailing_compound(down, 20)[19, 0], 0.99 ** 20 - 1)
    mixed = np.array([0.10, -0.10] * 10)[:, None]
    value = trailing_compound(mixed, 20)[19, 0]
    assert np.isclose(value, (1.10 * 0.90) ** 10 - 1) and not np.isclose(value, mixed.sum())
    assert np.isnan(trailing_compound(up, 20)[:19]).all()        # all 20 observations required
    r = np.random.default_rng(0).normal(size=(40, 1)) * 0.01
    assert np.isclose(trailing_compound(r, 20)[30, 0], np.prod(1 + r[11:31, 0]) - 1)  # includes t


def test_momentum_missing_input_is_not_filled():
    r = np.full((30, 2), 0.01)
    r[12, 0] = np.nan
    out = trailing_compound(r, 20)
    assert np.isnan(out[19:, 0]).all() and np.isfinite(out[19:, 1]).all()


def test_momentum_needs_only_the_sixty_day_input_window():
    r = np.random.default_rng(4).normal(size=(200, 3)) * 0.01
    t = 150
    window = r[t - 59:t + 1]                                     # the forecaster's input at t
    assert np.allclose(trailing_compound(window, 20)[-1], trailing_compound(r, 20)[t])


def test_primary_registry_has_exactly_five_concepts():
    assert CONCEPTS == ["T1", "T2", "T3", "C1", "C2"] and set(CONCEPT_LABELS) == set(CONCEPTS)
    assert CONCEPT_LABELS["T2"] == "Directional momentum"
    r = np.random.default_rng(5).normal(size=(80, 4)) * 0.01
    proxies, _ = compute_proxies(r, ["a", "b", "c", "d"], {"g": ["a", "b"]}, CFG)
    assert list(proxies) == CONCEPTS                             # no T4, no acceleration
    assert not set(EXPLORATORY) & set(proxies)
    accel = vol_acceleration(r, 5, 20, 1e-8)                     # exploratory only
    assert not np.allclose(accel[19:], proxies["T2"][19:])
