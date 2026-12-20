"""Unit tests for the redesigned study: target, twin model, proxies, readouts."""

import numpy as np
import torch

from src.data import compute_relative_targets, make_factor_panel
from src.models.itransformer import build_forecaster
from src.study2 import concepts as c2
from src.study2 import readouts as ro

CFG = {"d_model": 32, "n_blocks": 2, "n_heads": 4, "d_ff": 64, "dropout": 0.0, "head": "linear"}
CONCEPT_CFG = {"window": 20, "corr_window": 60, "log_eps": 1e-8, "ratio_eps": 1e-12}


def _returns(t: int = 300, n: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((t, n)) * 0.01 * np.exp(rng.standard_normal(n) * 0.3)


def test_relative_target_sums_to_zero_and_matches_definition() -> None:
    r = _returns()
    y = compute_relative_targets(r, 20)
    assert np.isnan(y[-20:]).all() and np.isfinite(y[:-20]).all()
    assert np.allclose(y[:-20].sum(axis=1), 0.0, atol=1e-10)
    v = np.log(np.sqrt((r[6:26] ** 2).mean(axis=0)) + 1e-8)
    assert np.allclose(y[5], v - v.mean())


def test_twin_tokens_ignore_other_industries_and_full_model_does_not() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 60, 8)
    x2 = x.clone()
    x2[:, :, 1:] = torch.randn(4, 60, 7)  # change every industry except the first
    for kind, invariant in (("twin", True), ("itransformer", False)):
        model = build_forecaster(kind, 60, CFG).eval()
        acts: dict[str, list[torch.Tensor]] = {}

        def capture(name: str, h: torch.Tensor, store=acts) -> torch.Tensor:
            store.setdefault(name, []).append(h[:, 0].detach())
            return h

        with torch.no_grad():
            y1 = model(x, capture)
            y2 = model(x2, capture)
        gaps = {name: float((a - b).abs().max()) for name, (a, b) in acts.items()}
        assert gaps["embedding"] < 1e-6  # the embedding never sees other industries
        if invariant:
            assert max(gaps.values()) < 1e-6 and float((y1[:, 0] - y2[:, 0]).abs().max()) < 1e-6
        else:
            assert gaps["block1.post_attention"] > 1e-4


def test_inference_time_mask_changes_full_model() -> None:
    torch.manual_seed(1)
    model = build_forecaster("itransformer", 60, CFG).eval()
    x = torch.randn(3, 60, 8)
    with torch.no_grad():
        full = model(x)
        model.self_only = True
        masked = model(x)
    assert float((full - masked).abs().max()) > 1e-5


def test_linear_head_is_real_valued() -> None:
    torch.manual_seed(2)
    model = build_forecaster("itransformer", 60, CFG).eval()
    with torch.no_grad():
        y = model(torch.randn(16, 60, 8))
    assert (y < 0).any() and (y > 0).any()


def test_proxies_match_definitions_and_do_not_look_ahead() -> None:
    r = _returns(t=200, n=8)
    inds = [f"I{i}" for i in range(8)]
    groups = {"a": ["I0", "I1", "I2"], "b": ["I3", "I4"]}
    p = c2.compute_proxies(r, inds, groups, CONCEPT_CFG)
    t, i = 150, 1
    win = r[t - 19:t + 1]
    log_vol = np.log(np.sqrt((win ** 2).mean(axis=0)) + 1e-8)
    assert np.isclose(p["T1"][t, i], log_vol[i])
    assert np.isclose(p["T2"][t, i], ((win[:, i] ** 2) * (win[:, i] < 0)).sum() / (win[:, i] ** 2).sum())
    assert np.isclose(p["T3"][t, i], (win[:, i] ** 2).max() / (win[:, i] ** 2).sum())
    assert np.isclose(p["C1"][t, i], np.delete(log_vol, i).mean())
    assert np.isclose(p["C2"][t, i], log_vol[[0, 2]].mean() - log_vol[3:].mean())
    assert np.isnan(p["C2"][t, 6]) and np.isnan(p["T1"][18]).all() and np.isfinite(p["T1"][19]).all()
    assert np.isclose(p["E_REL_VOL"][t, i], log_vol[i] - log_vol.mean())
    m = np.delete(r[t - 59:t + 1], i, axis=1).mean(axis=1)
    assert np.isclose(p["E_MKT_CORR"][t, i], np.corrcoef(r[t - 59:t + 1, i], m)[0, 1])
    r2 = r.copy()
    r2[t + 1:] = 9.0  # the future must not matter
    p2 = c2.compute_proxies(r2, inds, groups, CONCEPT_CFG)
    for name in p:
        assert np.allclose(p[name][:t + 1], p2[name][:t + 1], equal_nan=True)


def test_ranking_and_sparse_readout_recover_planted_coordinates() -> None:
    rng = np.random.default_rng(3)
    t, n, m = 400, 6, 12
    f = rng.standard_normal((t, n, m))
    proxy = 2.0 * f[:, :, 4] - 1.0 * f[:, :, 9] + 0.1 * rng.standard_normal((t, n))
    eligible = np.ones(n, dtype=bool)
    fit = ro.sparse_readouts(f, proxy, eligible, None, [1, 2, 4], min_obs=50)
    assert list(fit["order"][:2]) == [4, 9] and fit["top1"] == 4 and fit["sign"] == 1
    f_new = rng.standard_normal((t, n, m))
    proxy_new = 2.0 * f_new[:, :, 4] - 1.0 * f_new[:, :, 9]
    s1 = ro.score(ro.readout_values(f_new, fit["fits"][1]), proxy_new, eligible, 50)
    s2 = ro.score(ro.readout_values(f_new, fit["fits"][2]), proxy_new, eligible, 50)
    assert s2 > 0.99 > s1 > 0.7


def test_conditional_ranking_removes_a_confounded_coordinate() -> None:
    rng = np.random.default_rng(4)
    t, n = 600, 5
    own = rng.standard_normal((t, n))
    context = rng.standard_normal((t, n))
    proxy = 0.9 * own + 0.5 * context          # cross-variable proxy, mostly predictable from own
    f = np.stack([own + 0.05 * rng.standard_normal((t, n)),       # tracks own history only
                  context + 0.05 * rng.standard_normal((t, n)),   # tracks the context part
                  rng.standard_normal((t, n))], axis=-1)
    eligible = np.ones(n, dtype=bool)
    plain = ro.rank_coordinates(f, proxy, eligible, None, 50)
    cond = ro.rank_coordinates(f, proxy, eligible, [own], 50)
    assert plain["order"][0] == 0 and cond["order"][0] == 1
    assert abs(cond["scores"][0]) < 0.1
    stat = ro.partial_stat(f[:, :, 1], proxy, [own], eligible, 50)
    assert stat(np.arange(t)[None, :])[0] > 0.9


def test_factor_panel_has_or_lacks_a_common_factor() -> None:
    base = {"n_days": 3000, "seed": 5, "base_log_vol": -4.6, "common_phi": 0.98, "common_sd": 0.5,
            "idio_phi": 0.95, "idio_sd": 0.3, "start": "2000-01-03"}
    inds = [f"I{i}" for i in range(10)]
    shares = {}
    for load in (1.0, 0.0):
        frame, factor = make_factor_panel({**base, "common_load": load}, inds)
        lv = c2.own_log_vol(frame.to_numpy(), 20, 1e-8)[19:]
        lv = lv - lv.mean(axis=0)
        shares[load] = 1 - np.var(lv - lv.mean(axis=1, keepdims=True)) / np.var(lv)
        assert len(factor) == len(frame)
    assert shares[1.0] > 0.5 and shares[0.0] < 0.2


def test_k_rule_and_config_inheritance(tmp_path) -> None:
    from src.study2.pipeline import choose_k, load_study_config
    rows = [{"method": "sae", "k": 8, "drift_norm": 0.4}, {"method": "sae", "k": 16, "drift_norm": 0.2},
            {"method": "sae", "k": 32, "drift_norm": 0.1}]
    assert choose_k(rows, [8, 16, 32], 0.25) == {"k": 16, "qualified": True, "max_drift": 0.25,
                                                 "drift_norm_by_k": {8: 0.4, 16: 0.2, 32: 0.1}}
    assert choose_k(rows, [8, 16, 32], 0.05)["k"] == 32 and not choose_k(rows, [8, 16, 32], 0.05)["qualified"]
    (tmp_path / "a.yaml").write_text("x: 1\nd: {p: 1, q: 2}\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nd: {q: 3}\n")
    assert load_study_config(tmp_path / "b.yaml") == {"x": 1, "d": {"p": 1, "q": 3}}


def test_main_and_fold_configs_load_and_differ_only_in_dates() -> None:
    from src.study2.pipeline import load_study_config
    main, f1 = load_study_config("configs/study2.yaml"), load_study_config("configs/study2_fold1.yaml")
    assert main["data"]["horizon"] == 20 and main["data"]["target"] == "relative_log_vol"
    assert f1["secondary"] and not main["secondary"] and f1["data"]["end"] == "2010-12-31"
    for key in ("forecaster", "sae", "readouts", "thresholds", "statistics", "interventions", "concepts"):
        assert main[key] == f1[key]


def test_pooled_input_scaling_keeps_volatility_levels_visible(tmp_path) -> None:
    from src.data import load_prepared, prepare
    from src.study2.pipeline import load_study_config
    from src.utils import load_config
    cfg = load_study_config("configs/study2_smoke.yaml")
    groups = load_config(cfg["groups_file"])
    stds = {}
    for mode in ("per_industry", "pooled"):
        data_cfg = {**cfg["data"], "input_scaling": mode}
        prepare(data_cfg, groups, tmp_path / mode)
        prep = load_prepared(tmp_path / mode)
        stds[mode] = np.nanstd(prep.scaled()[prep.origins["train"]], axis=0)
        assert (len(set(np.round(prep.std, 12))) == 1) == (mode == "pooled")
    assert np.ptp(stds["per_industry"]) < 0.5 * np.ptp(stds["pooled"])
    b1 = load_study_config("configs/study2_b1.yaml")
    main = load_study_config("configs/study2.yaml")
    assert b1["data"]["input_scaling"] == "pooled" and not b1["secondary"]
    assert {k: v for k, v in b1.items() if k not in ("data", "run_name")} == \
           {k: v for k, v in main.items() if k not in ("data", "run_name")}


def test_rank_cache_does_not_change_results() -> None:
    rng = np.random.default_rng(7)
    f = rng.standard_normal((300, 5, 9))
    own = rng.standard_normal((300, 5))
    eligible = np.array([True, True, False, True, True])
    cache: dict = {}
    for trial in range(3):
        proxy = rng.standard_normal((300, 5)) + f[:, :, trial]
        proxy[rng.integers(0, 300, 5), rng.integers(0, 5, 5)] = np.nan if trial == 2 else 0.0
        for controls in (None, [own]):
            a = ro.rank_coordinates(f, proxy, eligible, controls, 50)
            b = ro.rank_coordinates(f, proxy, eligible, controls, 50, rank_cache=cache)
            assert np.array_equal(a["scores"], b["scores"]) and np.array_equal(a["order"], b["order"])
    assert len(cache) >= 4


def _confounded_panel(seed: int, t: int = 800, n: int = 5):
    rng = np.random.default_rng(seed)
    own = rng.standard_normal((t, n))
    ctx_a, ctx_b = rng.standard_normal((t, n)), rng.standard_normal((t, n))
    proxy = 1.5 * own + 0.5 * ctx_a + 0.5 * ctx_b      # mostly predictable from own history
    noise = lambda s: s * rng.standard_normal((t, n))  # noqa: E731
    f = np.stack([ctx_a + 2.0 * own + noise(0.05),     # carries context part A, dominated by own
                  ctx_a + 2.0 * own + noise(0.05),     # a redundant copy of the first
                  ctx_b - 2.0 * own + noise(0.05),     # carries context part B
                  own + noise(0.05),                   # own history only
                  rng.standard_normal((t, n))], axis=-1)
    return f, proxy, own


def test_residual_greedy_readout_fits_the_conditional_part() -> None:
    f, proxy, own = _confounded_panel(11)
    f_new, proxy_new, own_new = _confounded_panel(12)
    eligible = np.ones(f.shape[1], dtype=bool)
    old = ro.sparse_readouts(f, proxy, eligible, [own], [1, 2], min_obs=50)
    new = ro.residual_greedy_readouts(f, proxy, eligible, [own], [1, 2, 4], min_obs=50)
    assert new["top1"] == old["top1"] and new["sign"] == old["sign"]  # intervention plan unchanged
    assert set(new["greedy"][:2]) in ({0, 2}, {1, 2})                 # complementary, not the copy
    assert set(old["order"][:2].tolist()) == {0, 1}                    # the registered rule takes both copies

    def cond(fit, k):
        return ro.score(ro.readout_values(f_new, fit["fits"][k]), proxy_new, eligible, 50, [own_new])

    assert cond(new, 2) > 0.9 > cond(new, 1) > 0.5
    assert cond(new, 2) > cond(old, 2) + 0.1
    assert new["fits"][2]["cols"].tolist() == new["greedy"][:2]        # nested selections
    again = ro.residual_greedy_readouts(f, proxy, eligible, [own], [1, 2, 4], min_obs=50)
    assert again["greedy"] == new["greedy"]
    assert np.allclose(again["fits"][2]["coef"], new["fits"][2]["coef"])


def test_residual_greedy_readout_null_and_degenerate_cases() -> None:
    rng = np.random.default_rng(13)
    t, n = 800, 5
    own, proxy = rng.standard_normal((t, n)), rng.standard_normal((t, n))
    f = rng.standard_normal((t, n, 6))
    f[:, :, 5] = 0.0                                     # a constant coordinate is never selected
    eligible = np.ones(n, dtype=bool)
    fit = ro.residual_greedy_readouts(f, proxy, eligible, [own], [1, 2, 4, 8], min_obs=50)
    assert 5 not in fit["greedy"] and 8 not in fit["fits"] and len(fit["greedy"]) <= 5
    f_new, proxy_new, own_new = rng.standard_normal((t, n, 6)), rng.standard_normal((t, n)), rng.standard_normal((t, n))
    s = ro.score(ro.readout_values(f_new, fit["fits"][4]), proxy_new, eligible, 50, [own_new])
    assert abs(s) < 0.1
    # Only training rows enter the fit: evaluation arrays are not arguments of the function.
    allowed = np.array([True, True, False, True, True, False])
    sub = ro.residual_greedy_readouts(f, proxy, eligible, [own], [1, 2], min_obs=50, allowed=allowed)
    assert 2 not in sub["greedy"] and 2 not in sub["fits"]["all"]["cols"]


def test_greedy_selection_is_invariant_to_coordinate_scale() -> None:
    """Amendment B3 selects on unit-scaled coordinates; rescaling columns changes nothing."""
    rng = np.random.default_rng(0)
    t, n, m = 500, 5, 30
    controls = [rng.standard_normal((t, n)) for _ in range(3)]
    f = rng.standard_normal((t, n, m))
    f[:, :, 5] = f[:, :, 3] + 0.01 * rng.standard_normal((t, n))  # near duplicate
    f[:, :, 7] = 0.0  # constant coordinate
    proxy = (f[:, :, 3] + 0.7 * f[:, :, 9] - 0.5 * f[:, :, 20] + 0.3 * f[:, :, 28] + controls[0]
             + 0.5 * rng.standard_normal((t, n)))
    eligible = np.ones(n, dtype=bool)
    scale = np.exp(rng.uniform(-3, 3, m))
    a = ro.residual_greedy_readouts(f, proxy, eligible, controls, [1, 2, 4, 8], 50)
    b = ro.residual_greedy_readouts(f * scale, proxy, eligible, controls, [1, 2, 4, 8], 50)
    assert a["greedy"] == b["greedy"] and 7 not in a["greedy"]
    assert len(set(a["greedy"])) == len(a["greedy"])
    for k in (1, 2, 4, 8):
        assert list(a["fits"][k]["cols"]) == a["greedy"][:k]  # nested in k
        va, vb = ro.readout_values(f, a["fits"][k]), ro.readout_values(f * scale, b["fits"][k])
        assert np.isfinite(va).all() and np.allclose(va, vb, rtol=1e-5, atol=1e-6)


def test_centring_identity_and_shock_concentration_oracle() -> None:
    from src.study2 import secondary as sec

    rng = np.random.default_rng(1)
    y = rng.standard_normal((40, 6))
    y -= y.mean(axis=1, keepdims=True)
    pred = y + 0.3 * rng.standard_normal((40, 6)) + rng.standard_normal((40, 1))
    out = sec.centring_decomposition(y, pred)
    assert abs(out["identity_residual"]) < 1e-12 and out["centred_mse"] < out["raw_mse"]
    assert np.isclose(out["mean_violation"], (pred.mean(axis=1) ** 2).mean())

    r = _returns()
    groups = {"a": ["i0", "i1"], "b": ["i2", "i3"]}
    stored = c2.compute_proxies(r, [f"i{j}" for j in range(r.shape[1])], groups, CONCEPT_CFG)["T3"]
    rows = np.arange(r.shape[0])
    oracle = sec.shock_concentration_oracle(r, rows, 20)
    assert np.isnan(oracle[:19]).all() and np.isnan(stored[:19]).all()
    assert np.allclose(stored[19:], oracle[19:], atol=1e-9)


def test_unique_feature_statistic_weights_features_not_concepts() -> None:
    from src.study2 import secondary as sec

    sums = np.array([[2.0, 2.0], [4.0, 4.0], [10.0, 10.0]])  # concept means 2, 4, 10
    counts = np.ones((3, 2))
    idx = np.array([[0, 1]])
    stat = sec.unique_feature_stat(sums, counts, [7, 7, 9])  # two concepts share feature 7
    assert np.isclose(stat(idx)[0], (3.0 + 10.0) / 2)
    assert sec.unique_feature_stat(sums, counts, [None, None, None]) is None
