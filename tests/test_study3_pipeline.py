"""Gate logic, peer-mode forward pass, and subset contributions of Study 3."""

import numpy as np
import torch

from src.models.itransformer import ITransformer
from src.study3 import diagnostics as dg
from src.study3.pipeline import _date_bootstrap, gate_record, subset_effects, within_date_association


def _model() -> ITransformer:
    torch.manual_seed(0)
    return ITransformer(lookback=12, d_model=16, n_blocks=3, n_heads=4, d_ff=32, head="linear").eval()


def _mse(full: list[float], twin: list[float], p20: float, p60: float) -> dict[str, float]:
    out = {"persistence_20": p20, "persistence_60": p60}
    for s, f, t in zip((42, 123, 456), full, twin):
        out[f"itransformer|{s}"], out[f"twin|{s}"] = f, t
    return out


def test_gate_passes_only_when_every_condition_holds() -> None:
    seeds = [42, 123, 456]
    assert gate_record(_mse([0.8, 0.8, 0.8], [1.0, 1.0, 1.0], 1.2, 0.9), seeds, 42, 0.05)["passed"]
    # the mean is above the stronger persistence reference
    assert not gate_record(_mse([0.95, 0.95, 0.95], [1.2, 1.2, 1.2], 1.2, 0.9), seeds, 42, 0.05)["passed"]
    # the primary seed alone is above the stronger reference
    g = gate_record(_mse([0.92, 0.8, 0.8], [1.2, 1.2, 1.2], 1.2, 0.9), seeds, 42, 0.05)
    assert not g["passed"] and not g["conditions"]["primary_seed_beats_stronger_persistence"]
    # one seed loses to its twin
    g = gate_record(_mse([0.8, 0.8, 0.8], [1.0, 0.79, 1.0], 1.2, 0.9), seeds, 42, 0.05)
    assert not g["passed"] and not g["conditions"]["full_beats_twin_every_seed"]
    # the mean gain is below the minimum
    g = gate_record(_mse([0.8, 0.8, 0.8], [0.82, 0.82, 0.82], 1.2, 0.9), seeds, 42, 0.05)
    assert not g["passed"] and not g["conditions"]["mean_context_gain_at_least_min"]


def test_peer_mode_forward_matches_model_and_site_replacement() -> None:
    model = _model()
    x = torch.randn(4, 12, 6)
    clean = model(x)
    assert torch.allclose(dg.forward_peer_mode(model, x, {}), clean, atol=1e-6)
    model.branch_sites = True
    zero = model(x, lambda name, t: torch.zeros_like(t) if name == "block2.peer" else t)
    assert torch.allclose(dg.forward_peer_mode(model, x, {2: "zero"}), zero, atol=1e-5)
    uniform = dg.forward_peer_mode(model, x, {1: "uniform", 2: "uniform", 3: "uniform"})
    assert not torch.allclose(uniform, clean, atol=1e-5)


def test_subset_effects_change_only_the_requested_token_input() -> None:
    model = _model()
    model.branch_sites = True
    x = torch.randn(5, 12, 6)
    src = np.array([0, 1, 2, 3, 4])
    vectors = np.zeros((5, 2, 16))
    # not a constant vector: LayerNorm removes a shift common to all dimensions
    vectors[:, 1] = np.random.default_rng(0).standard_normal(16)
    for site in ("block2.output", "block2.attention", "block2.peer"):
        clean, delta = subset_effects(model, x, src, vectors, site, torch.device("cpu"))
        assert np.allclose(delta[:, 0], 0.0, atol=1e-6)          # a zero vector is a no-op
        assert np.abs(delta[:, 1]).max() > 1e-4
        assert np.allclose(clean, model(x).detach().numpy(), atol=1e-6)
    # at the last block output a single-token change cannot reach other tokens
    clean, delta = subset_effects(model, x, src, vectors, "block3.output", torch.device("cpu"))
    off = delta[:, 1].copy()
    off[np.arange(5), src] = 0.0
    assert np.abs(off).max() < 1e-6


def test_moments_variance_split_matches_direct_computation() -> None:
    model = _model()
    x = torch.randn(40, 12, 6)
    m = dg.collect(model, x, torch.device("cpu"), batch=16)[0]
    from src.study3.attention_contrast import block_inputs, branches
    a = branches(model.blocks[0].attention, block_inputs(model, x)[0]).a_full.double().numpy()
    total = ((a - a.mean((0, 1))) ** 2).sum()
    within = ((a - a.mean(1, keepdims=True)) ** 2).sum()
    t, b, w = m.variance("a_full")
    assert np.isclose(t, total, rtol=1e-6) and np.isclose(w, within, rtol=1e-6) and np.isclose(b, total - within, rtol=1e-5)


def test_within_date_association_and_date_bootstrap() -> None:
    rng = np.random.default_rng(0)
    proxy = rng.standard_normal((30, 9))
    assert within_date_association(proxy * 2 + 1, proxy) > 0.999
    assert np.isnan(within_date_association(np.ones((30, 9)), proxy))
    values, rows = rng.standard_normal(200) + 1.0, rng.integers(0, 50, 200)
    lo, hi = _date_bootstrap(values, rows, 50, {"block_length": 5, "n_boot": 200, "seed": 1})
    assert lo < values.mean() < hi


def test_relative_c1_properties() -> None:
    from src.study3.concepts import compute_proxies, relative
    rng = np.random.default_rng(3)
    r = 0.01 * (0.5 * rng.standard_normal((120, 1)) + rng.standard_normal((120, 6)))
    p = compute_proxies(r, {"window": 20, "long_window": 60, "log_eps": 1e-8, "ratio_eps": 1e-12})
    c1 = p["C1"][59:]
    rel = relative(c1)
    assert np.allclose(rel.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(rel[5, 2], c1[5, 2] - c1[5].mean())
    assert np.allclose(relative(c1 + 0.3), rel)              # a common shift of all row means cancels
    corr = np.corrcoef(r[:60], rowvar=False)                 # C2 keeps the uncentred row mean
    assert np.isclose(p["C2"][59, 1], np.delete(corr[1], 1).std())


def test_error_decomposition_identities() -> None:
    from src.study3.pipeline import error_decomposition
    rng = np.random.default_rng(0)
    y, pred = rng.standard_normal((80, 7)), rng.standard_normal((80, 7))
    d = error_decomposition(y, pred)
    assert np.isclose(d["between_industry"] + d["within_industry"], d["mse"])
    assert np.isclose(d["common_date"] + d["within_date"], d["mse"])
    shifted = error_decomposition(y, y + np.arange(7))       # a per-industry constant error only
    assert np.isclose(shifted["within_industry"], 0.0) and np.isclose(shifted["between_industry"], shifted["mse"])


def test_override_is_bound_to_run_and_gate_record(tmp_path, monkeypatch) -> None:
    import json
    from src.study3 import pipeline as pl
    monkeypatch.chdir(tmp_path)
    up = tmp_path / "outputs" / "old"
    (up / "_stages").mkdir(parents=True)
    (up / "gates.json").write_text(json.dumps({"passed": False}))

    class Fake:
        secondary, upstream_dir, cfg = False, up, {"run_name": "new"}

    monkeypatch.setattr(pl, "_require", lambda ctx, stage: None)
    monkeypatch.setattr(pl, "OVERRIDES", tmp_path / "overrides.json")
    try:
        pl._check_forecast_gate(Fake())
        raise AssertionError("a failed gate without an override must stop the run")
    except pl.GateError:
        pass
    sha = pl.sha256_file(up / "gates.json")
    (tmp_path / "overrides.json").write_text(json.dumps([{"run_name": "other", "gate_sha256": sha}]))
    try:
        pl._check_forecast_gate(Fake())
        raise AssertionError("an override for another run must not apply")
    except pl.GateError:
        pass
    (tmp_path / "overrides.json").write_text(json.dumps([{"run_name": "old", "gate_sha256": sha}]))
    pl._check_forecast_gate(Fake())                           # accepted
    (up / "gates.json").write_text(json.dumps({"passed": False, "edited": True}))
    try:
        pl._check_forecast_gate(Fake())
        raise AssertionError("an override must not survive a changed gate record")
    except pl.GateError:
        pass
