"""Arithmetic of the Study 3 target, proxies, and references."""

import numpy as np
import pytest

from src.study3.baselines import apply_ridge, fit_ridge, inner_split
from src.study3.concepts import compute_proxies
from src.study3.data import make_regime_panel
from src.study3.targets import (ewma_mean_corr, mean_future_corr, pooled_identity, row_stats,
                                trailing_corr_stats, window_corr)

CFG = {"window": 20, "long_window": 60, "log_eps": 1e-8, "ratio_eps": 1e-12}


def _returns(t: int = 200, n: int = 7, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.01 * (0.6 * rng.standard_normal((t, 1)) + rng.standard_normal((t, n)))


def test_window_corr_matches_numpy_and_is_valid() -> None:
    w = _returns(20)
    c = window_corr(w)
    assert np.allclose(c, np.corrcoef(w, rowvar=False), atol=1e-12)
    assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1.0) and np.abs(c).max() <= 1.0


def test_target_endpoints_and_direct_calculation() -> None:
    r = _returns()
    y = mean_future_corr(r, 20)
    t, i = 50, 3
    direct = np.mean([np.corrcoef(r[t + 1:t + 21, i], r[t + 1:t + 21, j])[0, 1] for j in range(7) if j != i])
    assert y[t, i] == pytest.approx(direct, abs=1e-12)
    assert np.isnan(y[-20:]).all() and np.isfinite(y[:-20]).all()
    changed = r.copy()
    changed[t] += 1.0          # the origin day itself is not in the target window
    changed[t + 21] += 1.0     # nor is the day after the window
    assert mean_future_corr(changed, 20)[t, i] == pytest.approx(y[t, i], abs=1e-12)
    changed[t + 20, i] += 1.0  # the last target day is
    assert mean_future_corr(changed, 20)[t, i] != pytest.approx(y[t, i], abs=1e-6)


def test_pooled_identity_and_affine_invariance() -> None:
    w = _returns(60)
    mean, _ = row_stats(window_corr(w))
    assert np.allclose(mean, pooled_identity(w), atol=1e-12)
    assert np.allclose(mean, row_stats(window_corr(3.7 * w + 0.2))[0], atol=1e-10)


def test_undefined_windows_are_nan_not_zero() -> None:
    r = _returns()
    r[100, 2] = np.nan
    y = mean_future_corr(r, 20)
    assert np.isnan(y[80:100]).all() and np.isfinite(y[100]).all()
    r = _returns()
    r[60:80, 4] = 0.0
    assert np.isnan(mean_future_corr(r, 20)[59]).all()


def test_proxies_do_not_look_ahead_and_match_definitions() -> None:
    r = _returns()
    p = compute_proxies(r, CFG)
    q = r.copy()
    q[151:] += 0.5
    p2 = compute_proxies(q, CFG)
    for name in p:
        assert np.allclose(p[name][:151], p2[name][:151], equal_nan=True)
    t, i = 150, 1
    last20, last60 = r[t - 19:t + 1, i], r[t - 59:t + 1, i]
    assert p["T1"][t, i] == pytest.approx(np.log(np.sqrt(np.mean(last20 ** 2)) + 1e-8))
    assert p["T2"][t, i] == pytest.approx(np.sum(last20[last20 < 0] ** 2) / np.sum(last20 ** 2), rel=1e-9)
    assert p["T3"][t, i] == pytest.approx(p["T1"][t, i] - np.log(np.sqrt(np.mean(last60 ** 2)) + 1e-8))
    corr = np.corrcoef(r[t - 59:t + 1], rowvar=False)
    others = np.delete(corr[i], i)
    assert p["C1"][t, i] == pytest.approx(others.mean()) and p["C2"][t, i] == pytest.approx(others.std())
    assert np.isnan(p["C1"][:59]).all() and np.isfinite(p["C1"][59:]).all()


def test_c2_zero_for_constant_row_and_permutation_invariant() -> None:
    rng = np.random.default_rng(1)
    f, e = rng.standard_normal((60, 1)), rng.standard_normal((60, 5))
    base = 0.5 * f + e
    corr = np.full((5, 5), 0.3)
    np.fill_diagonal(corr, 1.0)
    assert np.allclose(row_stats(corr)[1], 0.0)
    perm = [0, 3, 1, 4, 2]                                    # industry 0 fixed, peers permuted
    m1, s1 = trailing_corr_stats(base, 60)
    m2, s2 = trailing_corr_stats(base[:, perm], 60)
    assert m1[-1, 0] == pytest.approx(m2[-1, 0]) and s1[-1, 0] == pytest.approx(s2[-1, 0])


def test_t2_bounds() -> None:
    r = np.abs(_returns())
    assert np.nanmax(compute_proxies(r, CFG)["T2"]) == pytest.approx(0.0, abs=1e-9)
    assert np.nanmin(compute_proxies(-r, CFG)["T2"]) == pytest.approx(1.0, abs=1e-6)


def test_ewma_is_causal_and_bounded() -> None:
    r = _returns(300)
    a = ewma_mean_corr(r, 0.97, 60)
    q = r.copy()
    q[200:] *= -3.0
    b = ewma_mean_corr(q, 0.97, 60)
    assert np.allclose(a[:200], b[:200], equal_nan=True)
    assert np.isnan(a[:59]).all() and np.isfinite(a[59:]).all() and np.abs(a[59:]).max() <= 1.0
    first = np.corrcoef(r[:60], rowvar=False)
    assert a[59, 0] == pytest.approx((first[0].sum() - 1) / 6)


def test_inner_split_is_chronological_with_purge() -> None:
    fit, score = inner_split(np.arange(1000), 0.15, 20)
    assert fit[-1] == 829 and score[0] == 850 and len(score) == 150


def test_ridge_recovers_linear_map() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 3))
    y = x @ np.array([1.0, -2.0, 0.5]) + 0.3
    assert np.allclose(apply_ridge(x, fit_ridge(x, y, 1e-10)), y, atol=1e-6)


def test_regime_panel_marginals_and_dependence() -> None:
    cfg = {"seed": 1, "n_days": 60000, "start": "1990-01-01", "scale": 0.01,
           "loadings": [0.3, 0.8], "p_switch": [0.01, 0.01]}
    frame, state = make_regime_panel(cfg, [f"i{k}" for k in range(6)])
    r, s = frame.to_numpy(), state.to_numpy()
    for value, load in ((0, 0.3), (1, 0.8)):
        part = r[s == value]
        assert part.std(axis=0) == pytest.approx(0.01, rel=0.03)
        corr = np.corrcoef(part, rowvar=False)
        assert corr[~np.eye(6, dtype=bool)].mean() == pytest.approx(load ** 2, abs=0.02)
    assert 200 < np.abs(np.diff(s)).sum() < 1000
    # own-history statistics carry no state information: lag-one products are uninformative
    own = np.abs(r[:, 0])
    assert abs(np.corrcoef(own, s)[0, 1]) < 0.02


def test_relative_references_are_centred_and_causal() -> None:
    from src.data import Prepared
    from src.study3.baselines import reference_forecasts
    r = _returns(700, 7)
    y = mean_future_corr(r, 20)
    y = y - y.mean(axis=1, keepdims=True)
    prep = Prepared(returns=r, dates=np.arange(700), industries=[str(i) for i in range(7)], targets=y,
                    origins={"train": np.arange(59, 500), "val": np.arange(520, 660), "test": np.arange(0)},
                    mean=np.zeros(7), std=np.ones(7), lookback=60, horizon=20)
    cfg = {"ewma_decays": [0.94, 0.99], "ewma_warmup": 60, "ridge_alphas": [1e-2, 1.0], "inner_frac": 0.15}
    refs, rec = reference_forecasts(prep, compute_proxies(r, CFG), cfg, relative=True)
    for name in ("persistence_20", "persistence_60", "ewma"):
        assert np.allclose(refs[name][59:].sum(axis=1), 0.0, atol=1e-10)
    assert rec["relative"] and rec["inner_score_origins"] == 66
    assert np.isfinite(refs["ridge_context"][59:680]).all()
