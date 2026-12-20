"""Shared fixtures for the unit tests (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import INDUSTRIES_49, Prepared, assign_origins, compute_targets, make_synthetic
from src.utils import load_config


@pytest.fixture(scope="session")
def groups() -> dict:
    return load_config("configs/industry_groups.yaml")


@pytest.fixture(scope="session")
def smoke_cfg() -> dict:
    return load_config("configs/smoke.yaml")


@pytest.fixture(scope="session")
def prep(smoke_cfg, groups) -> Prepared:
    cfg = smoke_cfg["data"]
    frame = make_synthetic(cfg["synthetic"], groups).loc[cfg["start"]:cfg["end"]]
    returns = frame.to_numpy()
    dates = frame.index.to_numpy().astype("datetime64[D]")
    origins, _ = assign_origins(returns, dates, cfg)
    n_train = int((dates <= np.datetime64(cfg["train_end"])).sum())
    return Prepared(returns=returns, dates=dates, industries=list(INDUSTRIES_49),
                    targets=compute_targets(returns, cfg["horizon"]), origins=origins,
                    mean=returns[:n_train].mean(axis=0), std=returns[:n_train].std(axis=0),
                    lookback=cfg["lookback"], horizon=cfg["horizon"])


@pytest.fixture()
def tiny_model():
    from src.models.itransformer import ITransformer
    torch.manual_seed(0)
    return ITransformer(lookback=60, d_model=16, n_blocks=3, n_heads=4, d_ff=32, dropout=0.1).eval()


@pytest.fixture()
def tiny_mlp():
    from src.models.itransformer import ChannelMLP
    torch.manual_seed(0)
    return ChannelMLP(lookback=60, d_model=16, n_blocks=3, d_ff=32, dropout=0.1).eval()
