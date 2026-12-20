"""Forecaster, sparse autoencoder, and intervention instrumentation tests."""

from __future__ import annotations

import copy

import numpy as np
import torch

from src import interventions as iv
from src.models.sae import TopKSAE


def _x(batch: int = 3) -> torch.Tensor:
    return torch.randn(batch, 60, 49, generator=torch.Generator().manual_seed(1))


def test_output_shape_positivity_and_finite_gradients(tiny_model):
    tiny_model.train()
    y = tiny_model(_x())
    assert y.shape == (3, 49) and (y > 0).all()
    y.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in tiny_model.parameters())


def test_permutation_equivariance(tiny_model):
    x = _x()
    perm = torch.randperm(49, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(tiny_model(x)[:, perm], tiny_model(x[:, :, perm]), atol=1e-5)


def test_plain_and_instrumented_forward_agree_and_sites_are_named(tiny_model):
    x = _x()
    seen = []
    out = tiny_model(x, lambda name, h: (seen.append(name), h)[1])
    assert torch.equal(out, tiny_model(x))
    assert seen == ["embedding", "block1.post_attention", "block1.output",
                    "block2.post_attention", "block2.output", "block3.post_attention",
                    "block3.output", "pre_head"] == tiny_model.sites


def test_callback_replaces_the_downstream_tensor(tiny_model):
    x = _x()
    changed = tiny_model(x, lambda name, h: h + 1.0 if name == "block1.output" else h)
    assert not torch.allclose(changed, tiny_model(x))
    identity = tiny_model(x, iv.replace_site("block1.output", lambda h: h.clone()))
    assert torch.equal(identity, tiny_model(x))               # replacement equal to the original


def test_mlp_has_no_cross_token_path(tiny_mlp):
    x = _x()
    x2 = x.clone()
    x2[:, :, 7] += 3.0
    a, b = tiny_mlp(x), tiny_mlp(x2)
    others = [i for i in range(49) if i != 7]
    assert torch.equal(a[:, others], b[:, others]) and not torch.allclose(a[:, 7], b[:, 7])
    assert "block1.post_attention" not in tiny_mlp.sites


def test_sae_shape_sparsity_and_unit_decoder():
    torch.manual_seed(0)
    sae = TopKSAE(16, 64, 8)
    h = torch.randn(100, 16)
    h_hat, z = sae(h)
    assert h_hat.shape == h.shape and z.shape == (100, 64) and torch.isfinite(h_hat).all()
    assert (z >= 0).all() and ((z > 0).sum(dim=1) <= 8).all()
    with torch.no_grad():
        sae.W_d.mul_(3.0)
    sae.normalize_decoder()
    assert torch.allclose(sae.W_d.norm(dim=0), torch.ones(64), atol=1e-6)
    assert torch.equal(sae.direction(5), sae.W_d[:, 5])       # decoder column, not encoder row
    dense = TopKSAE(16, 64, None)
    assert ((dense.encode(h) > 0).sum(dim=1) > 8).any()


def _deltas(model, site, alphas, n_ex=6):
    x = _x(n_ex)
    src = np.arange(n_ex) * 5 % 49
    coef = np.linspace(0.5, 2.0, n_ex)
    dirs = np.random.default_rng(0).normal(size=(2, 16)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    clean, deltas = iv.intervention_deltas(model, x, src, coef, dirs, alphas, site, 100.0,
                                           torch.device("cpu"))
    return x, src, coef, dirs, clean, deltas


def test_intervention_identity_arithmetic_and_single_token(tiny_model):
    before = copy.deepcopy(tiny_model.state_dict())
    x, src, coef, dirs, clean, deltas = _deltas(tiny_model, "block1.output", [0.0, -1.0, 1.0])
    assert np.abs(deltas[:, :, 0]).max() < 1e-8               # alpha = 0 is the clean forward
    assert np.abs(deltas[:, :, 1]).max() > 0
    captured = {}

    def capture(name, h):
        if name == "block1.output":
            captured["h"] = h.clone()
        return h

    tiny_model(x, capture)
    src_t = torch.as_tensor(src)
    delta = torch.as_tensor(-1.0 * coef[:, None] * dirs[0][None, :], dtype=torch.float32)
    seen = {}

    def spy(name, h):
        out = iv.add_at_token("block1.output", src_t, delta)(name, h)
        if name == "block1.output":
            seen["h"] = out.clone()
        return out

    pred = tiny_model(x, spy)
    diff = seen["h"] - captured["h"]
    rows = torch.arange(len(src))
    assert torch.allclose(diff[rows, src_t], delta, atol=1e-6)  # h - z_j * d_j at the source token
    diff[rows, src_t] = 0.0
    assert diff.abs().max() == 0.0                              # no other token modified
    assert np.allclose(pred.detach().numpy() / 100.0 - clean, deltas[:, 0, 1], atol=1e-7)
    assert np.isclose(np.linalg.norm(dirs[0]), 1.0) and np.isclose(np.linalg.norm(dirs[1]), 1.0)
    after = tiny_model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # weights untouched


def test_residual_is_preserved_by_feature_ablation():
    torch.manual_seed(0)
    sae = TopKSAE(16, 64, 8)
    h = torch.randn(10, 16)
    h_hat, z = sae(h)
    residual = h - h_hat
    j = int(z[0].argmax())
    h_prime = h[0] - z[0, j] * sae.direction(j)
    z_removed = z[0].clone()
    z_removed[j] = 0.0
    assert torch.allclose(h_prime, sae.decode(z_removed) + residual[0], atol=1e-5)


def test_offdiagonal_effects(tiny_model, tiny_mlp):
    _, src, _, _, _, final = _deltas(tiny_model, "block3.output", [1.0])
    assert iv.max_offdiagonal(final, src) <= 1e-6 and np.abs(final).max() > 1e-6
    _, src, _, _, _, early = _deltas(tiny_model, "block1.output", [1.0])
    assert iv.max_offdiagonal(early, src) > 1e-6                # attention propagates
    _, src, _, _, _, mlp = _deltas(tiny_mlp, "block1.output", [1.0])
    assert iv.max_offdiagonal(mlp, src) <= 1e-6


def test_effect_measures_and_localization():
    deltas = np.zeros((2, 5))
    deltas[0] = [1.0, -2.0, 0.0, 0.0, 1.0]
    deltas[1] = [0.0, 0.0, 3.0, 0.0, 0.0]
    src = np.array([0, 2])
    m = iv.effect_measures(deltas, src)
    assert np.allclose(m["self_abs"], [1.0, 3.0]) and np.allclose(m["other_abs"], [0.75, 0.0])
    assert np.allclose(m["all_abs"], [0.8, 0.6])
    loc = iv.group_localization(deltas, src, np.array([0, 0, -1, -1, -1]))
    assert np.isclose(loc[0], 2.0 - 1.0 / 3) and np.isnan(loc[1])
    mat = iv.source_target_matrix(deltas, src, 5)
    assert np.isnan(mat["abs"][1]).all() and mat["count"].tolist() == [1, 0, 1, 0, 0]
