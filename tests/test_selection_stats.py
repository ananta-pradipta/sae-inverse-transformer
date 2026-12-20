"""Selection determinism, statistics, and the held-out test lock."""

from __future__ import annotations

import numpy as np
import pytest

from src import evaluate as ev
from src.select_features import (choose_h1_site, matched_control_features, random_unit_directions,
                                 select_candidate)
from src.statistics import (association, block_bootstrap_indices, bootstrap_summary, holm,
                            per_industry_spearman)
from src.store import Store, TestLockedError

SEL = {"min_active": 0.01, "max_active": 0.95, "min_obs": 50, "min_industry_frac": 0.5}


def _features(t=200, n=6, p=8, seed=0):
    rng = np.random.default_rng(seed)
    proxy = rng.normal(size=(t, n))
    feats = np.maximum(rng.normal(size=(t, n, p)), 0.0)
    feats[:, :, 3] = np.maximum(-proxy + 0.3 * rng.normal(size=(t, n)), 0.0)   # inverse concept
    feats[:, :, 5] = feats[:, :, 3]                                            # exact tie
    feats[:, :, 6] = 0.0                                                       # dead
    return feats, proxy


def test_selection_is_deterministic_signed_and_breaks_ties_by_lower_index():
    feats, proxy = _features()
    eligible = np.ones(6, dtype=bool)
    rec = select_candidate(feats, proxy, eligible, True, SEL)
    assert rec["feature"] == 3 and rec["sign"] == -1 and rec["val_score"] < 0
    assert rec == select_candidate(feats, proxy, eligible, True, SEL)
    assert rec["n_eligible_coordinates"] == 7                   # the dead feature is excluded


def test_no_candidate_is_reported_not_invented():
    feats = np.zeros((200, 6, 4))
    rec = select_candidate(feats, np.random.default_rng(0).normal(size=(200, 6)),
                           np.ones(6, dtype=bool), True, SEL)
    assert rec["feature"] is None and rec["sign"] is None


def test_signed_mean_does_not_hide_sign_disagreement_and_zero_fills_invalid():
    rng = np.random.default_rng(1)
    proxy = rng.normal(size=(300, 4))
    feat = proxy.copy()
    feat[:, 1] *= -1.0                                          # opposite sign in one industry
    feat[:, 3] = 1.0                                            # constant: invalid correlation
    rho = per_industry_spearman(feat, proxy, np.ones(4, dtype=bool), 50)
    assert np.allclose(rho[:3], [1.0, -1.0, 1.0]) and np.isnan(rho[3])
    score, coverage = association(feat, proxy, np.ones(4, dtype=bool), 50)
    assert np.isclose(score, 0.25) and np.isclose(coverage, 0.75)


def test_ineligible_industries_and_missing_proxy_rows():
    rng = np.random.default_rng(2)
    proxy = rng.normal(size=(120, 3))
    feat = proxy + 0.01 * rng.normal(size=(120, 3))
    proxy[:80, 2] = np.nan                                      # 40 valid rows < min_obs
    eligible = np.array([True, False, True])
    rho = per_industry_spearman(feat, proxy, eligible, 50)
    assert rho[0] > 0.95 and np.isnan(rho[1]) and np.isnan(rho[2])
    assert np.isclose(association(feat, proxy, eligible, 50)[0], rho[0] / 2)


def test_block_bootstrap_resamples_whole_contiguous_date_blocks():
    idx = block_bootstrap_indices(100, 20, 50, 2026)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100
    blocks = idx.reshape(50, 5, 20)
    assert (np.diff(blocks, axis=2) == 1).all()
    assert np.array_equal(idx, block_bootstrap_indices(100, 20, 50, 2026))
    feat, proxy = np.arange(300.0).reshape(100, 3), np.arange(300.0).reshape(100, 3)
    seen = []
    ev.bootstrap_statistic(lambda i: (seen.append(i.shape), np.zeros(i.shape[0]))[1], 100, 20, 10, 1)
    assert seen[0] == (1, 100) and all(s[1] == 100 for s in seen)
    assert feat[idx[0]].shape == (100, 3)                       # industries move jointly


def test_bootstrap_p_value_and_holm_family_of_nine():
    out = bootstrap_summary(1.0, np.full(199, 1.0))
    assert np.isclose(out["p_raw"], 1 / 200)
    assert bootstrap_summary(0.0, np.zeros(99))["p_raw"] == 1.0
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    tests = [{"hypothesis": "H", "subtest": str(i), "estimate": 0.5, "ci_low": 0.1, "ci_high": 0.9,
              "p_raw": 0.001, "threshold": 0.2} for i in range(8)]
    tests.append({"hypothesis": "H", "subtest": "missing", "estimate": np.nan, "ci_low": np.nan,
                  "ci_high": np.nan, "p_raw": 1.0, "threshold": 0.2})
    table = ev.hypothesis_table(tests, 0.05)
    assert len(table) == 9 and all(r["family_size"] == 9 for r in table)
    assert np.isclose(table[0]["p_holm"], 0.009) and table[0]["decision"] == "supported"
    assert table[8]["p_holm"] == 1.0 and table[8]["decision"] == "not evaluable"


def test_decision_rule_is_exhaustive_and_tests_against_zero():
    d = ev.decide
    assert d(0.30, 0.001, 0.01, 0.20, 0.05) == "supported"
    assert d(0.10, 0.001, 0.01, 0.20, 0.05) == "statistically detectable but practically weak"
    assert d(0.30, 0.20, 0.60, 0.20, 0.05) == "inconclusive"     # relevant size, not established
    assert d(0.10, 0.02, 0.18, 0.20, 0.05) == "inconclusive"     # raw p only
    assert d(0.10, 0.30, 0.90, 0.20, 0.05) == "unsupported"
    assert d(-0.30, 0.99, 1.0, 0.20, 0.05) == "unsupported"
    assert d(float("nan"), 1.0, 1.0, 0.20, 0.05) == "not evaluable"
    assert d(0.01, 0.30, 0.90, 0.0, 0.05) == "unsupported"       # zero-threshold test
    assert d(0.01, 0.001, 0.009, 0.0, 0.05) == "supported"
    rows = [{"hypothesis": "H2a", "decision": "supported"}, {"hypothesis": "H2a", "decision": "unsupported"},
            {"hypothesis": "H2b", "decision": "unsupported"}, {"hypothesis": "H2b", "decision": "not evaluable"},
            {"hypothesis": "H3b", "decision": "inconclusive"}]
    overall = {r["hypothesis"]: r["overall"] for r in ev.summarize_hypotheses(rows)}
    assert overall == {"H2a": "partially supported", "H2b": "unsupported", "H3b": "inconclusive"}


def test_h3a_conditional_ratio_with_zero_for_unavailable_concepts():
    contrasts = {"T1": (np.array([1.0, 3.0, 2.0]), np.array([0, 0, 4])),   # mean 2.0
                 "T2": (np.array([4.0]), np.array([2])),                   # mean 4.0
                 "T3": None, "C1": None, "C2": None}                       # contribute zero
    sums, counts = ev.h3a_arrays(contrasts, 6)
    assert sums.shape == (5, 6)
    identity = np.arange(6)[None, :]
    assert np.isclose(ev.h3a_stat(sums, counts)(identity)[0], (2.0 + 4.0) / 5)
    # resample that contains no T2 example: T2 contributes zero there (fixed rule)
    assert np.isclose(ev.h3a_stat(sums, counts)(np.array([[0, 0, 4, 4, 1, 1]]))[0], 2.0 / 5)
    # secondary date-level statistic: zero-filled dates
    assert np.isclose(ev.h3a_date_level_stat(sums, counts)(identity)[0],
                      ((2.0 + 2.0) / 6 + 4.0 / 6) / 5)
    assert ev.run_test(None, 6, {"block_length": 2, "n_boot": 5, "seed": 1})["p_raw"] == 1.0


def test_partial_association_removes_a_shared_driver():
    from src.statistics import partial_association
    rng = np.random.default_rng(6)
    driver = rng.normal(size=(400, 3))
    feat = driver + 0.3 * rng.normal(size=(400, 3))
    proxy = driver + 0.3 * rng.normal(size=(400, 3))
    eligible = np.ones(3, dtype=bool)
    raw = association(feat, proxy, eligible, 50)[0]
    partial, coverage = partial_association(feat, proxy, [driver], eligible, 50)
    assert raw > 0.8 and abs(partial) < 0.15 and coverage == 1.0


def test_matched_controls_exclude_selected_features_and_are_deterministic():
    rng = np.random.default_rng(3)
    z = np.maximum(rng.normal(size=(100, 5, 30)), 0.0)
    controls = matched_control_features(z, 4, {4, 7, 9}, 5, SEL)
    assert len(controls) == 5 and not {4, 7, 9} & set(controls)
    assert controls == matched_control_features(z, 4, {4, 7, 9}, 5, SEL)
    dirs = random_unit_directions(20, 16, [2026, 42, 0, 0])
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-6)
    assert np.array_equal(dirs, random_unit_directions(20, 16, [2026, 42, 0, 0]))


def test_h1_site_is_fixed_from_validation_with_fallback():
    metrics = {"a": {"r2": 0.9, "rel_rmse_degradation": 0.05},
               "b": {"r2": 0.95, "rel_rmse_degradation": 0.2}}
    assert choose_h1_site(metrics, ["a", "b"], 0.8, 0.1, "b") == ("a", True)
    assert choose_h1_site(metrics, ["b"], 0.8, 0.1, "b") == ("b", False)


def test_test_split_is_locked_for_selection(prep, tmp_path):
    locked = Store(tmp_path, tmp_path, unlocked=False)
    assert len(locked.origins(prep, "val")) > 0
    with pytest.raises(TestLockedError):
        locked.origins(prep, "test")
    with pytest.raises(TestLockedError):
        locked.load_act("itransformer", 42, "embedding", "test")
    assert len(Store(tmp_path, tmp_path, unlocked=True).origins(prep, "test")) > 0


def test_pipeline_gates_refuse_without_approval(tmp_path, monkeypatch):
    import src.pipeline as pl
    from src.utils import load_config
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    import shutil, pathlib
    root = pathlib.Path(pl.__file__).resolve().parents[1]
    shutil.copy(root / "configs" / "industry_groups.yaml", tmp_path / "configs")
    cfg = load_config(root / "configs" / "main.yaml")
    shutil.copy(root / "configs" / "main.yaml", tmp_path / "configs")
    ctx = pl.Ctx(cfg, "configs/main.yaml")
    assert not ctx.smoke
    for gate in ("protocol", "forecast", "manifest"):
        with pytest.raises(pl.GateError):
            pl._check_gate(ctx, gate)
    with pytest.raises(pl.GateError):
        pl.stage_test(ctx, unlock=True)                         # no frozen selection exists
    (tmp_path / "preregistration").mkdir()
    (tmp_path / "preregistration" / "protocol.md").write_text("draft")
    pl.stage_approve(ctx, "protocol", "tester")
    pl._check_gate(ctx, "protocol")
    record = pl._approvals()[-1]
    assert "configs/main.yaml" in record["bound_files"]         # approval binds the configuration
    assert "configs/industry_groups.yaml" in record["bound_files"]
    with open(tmp_path / "configs" / "main.yaml", "a") as handle:
        handle.write("# changed after approval\n")
    with pytest.raises(pl.GateError):
        pl._check_gate(ctx, "protocol")                         # configuration changed
    shutil.copy(root / "configs" / "main.yaml", tmp_path / "configs")
    pl._check_gate(ctx, "protocol")
    (tmp_path / "preregistration" / "protocol.md").write_text("edited after approval")
    with pytest.raises(pl.GateError):
        pl._check_gate(ctx, "protocol")                         # hash no longer matches


def test_confirmatory_family_has_nine_tests_on_the_smoke_run():
    import pathlib
    import pandas as pd
    path = pathlib.Path("outputs/smoke/tables/hypothesis_tests.csv")
    if not path.exists():
        pytest.skip("smoke run not present")
    table = pd.read_csv(path)
    assert len(table) == 9 and (table["family_size"] == 9).all()
    assert table["hypothesis"].value_counts().to_dict() == {"H2a": 3, "H2b": 2, "H2c": 2, "H3a": 1, "H3b": 1}
    concepts = set(pd.read_csv("outputs/smoke/tables/feature_selection.csv")["concept"])
    assert concepts == {"T1", "T2", "T3", "C1", "C2"}
