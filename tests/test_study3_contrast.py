"""Identities of the local attention contrast."""

import torch

from src.models.itransformer import ITransformer
from src.study3.attention_contrast import block_inputs, branches


def _model() -> ITransformer:
    torch.manual_seed(0)
    return ITransformer(lookback=12, d_model=16, n_blocks=2, n_heads=4, d_ff=32, head="linear").eval()


def test_branches_match_clean_forward_and_identities() -> None:
    model = _model()
    x = torch.randn(3, 12, 7)
    inputs = block_inputs(model, x)
    assert len(inputs) == 2
    for l, h in enumerate(inputs):
        att = model.blocks[l].attention
        br = branches(att, h)
        clean, _ = att(h, h, h, need_weights=False)
        assert torch.allclose(br.a_full, clean, atol=1e-6)
        d = h.shape[-1]
        v = h @ att.in_proj_weight[2 * d:].T + att.in_proj_bias[2 * d:]
        assert torch.allclose(br.a_self, att.out_proj(v), atol=1e-5)
        assert torch.allclose(br.delta, br.peer - br.self_term, atol=1e-5)
        assert torch.all(br.p_self > 0) and torch.all(br.p_self < 1)


def test_block_input_reproduces_post_attention_site() -> None:
    model = _model()
    x = torch.randn(2, 12, 5)
    seen = {}
    model(x, lambda name, h: seen.setdefault(name, h))
    h = block_inputs(model, x)[1]
    br = branches(model.blocks[1].attention, h)
    assert torch.allclose(model.blocks[1].norm1(h + br.a_full), seen["block2.post_attention"], atol=1e-6)


def test_single_token_contrast_is_zero() -> None:
    model = _model()
    h = block_inputs(model, torch.randn(2, 12, 1))[0]
    br = branches(model.blocks[0].attention, h)
    assert torch.allclose(br.delta, torch.zeros_like(br.delta), atol=1e-6)


def test_self_branch_ignores_peers() -> None:
    model = _model()
    att = model.blocks[0].attention
    h = torch.randn(1, 6, 16)
    h2 = h.clone()
    h2[:, 1:] = torch.randn(1, 5, 16)
    assert torch.allclose(branches(att, h).a_self[:, 0], branches(att, h2).a_self[:, 0], atol=1e-6)


def test_branch_sites_leave_forecasts_unchanged_and_decompose() -> None:
    model = _model()
    x = torch.randn(3, 12, 7)
    clean = model(x)
    seen = {}
    model.branch_sites = True
    assert "block2.peer" in model.sites and "block2.attention" in model.sites
    out = model(x, lambda name, h: seen.setdefault(name, h))
    assert torch.equal(out, clean)                       # instrumentation is exact
    h = block_inputs(model, x)[1]
    br = branches(model.blocks[1].attention, h)
    bias = model.blocks[1].attention.out_proj.bias
    assert torch.allclose(seen["block2.attention"], br.own + br.peer + bias, atol=1e-5)
    assert torch.allclose(seen["block2.peer"], br.peer, atol=1e-6)
    # replacing the peer message by a copy of itself leaves forecasts unchanged
    same = model(x, lambda name, t: t.clone() if name == "block2.peer" else t)
    assert torch.allclose(same, clean, atol=1e-6)
    # removing the peer message at one block equals a = own + bias there
    zero = model(x, lambda name, t: torch.zeros_like(t) if name == "block2.peer" else t)
    manual = model(x, lambda name, t: (br.own + bias) if name == "block2.attention" else t)
    assert torch.allclose(zero, manual, atol=1e-5)
    assert not torch.allclose(zero, clean, atol=1e-4)
    model.branch_sites = False
    assert "block2.peer" not in model.sites


def test_uniform_term_equals_peer_under_uniform_weights() -> None:
    att = _model().blocks[0].attention
    h = torch.randn(1, 1, 16).repeat(2, 6, 1)            # identical tokens give uniform attention
    br = branches(att, h)
    assert torch.allclose(br.uniform, br.peer, atol=1e-5)
