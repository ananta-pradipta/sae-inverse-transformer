"""Study 3 pilot: variance decomposition of the local attention contrast.

For every frozen full forecaster of a Study 2 run and every block, this script
measures, on training and validation origins only (the test split is never
read, and no concept or target label is used):

* the total variance of the block input ``h``, the full attention output
  ``a_full``, the self-only output ``a_self``, the contrast ``delta`` and the
  peer message ``peer``, and the share of each that is common to all industries
  on a date;
* how much of ``a_full``, ``delta`` and ``peer`` is a linear function of the
  token's own block input, pooled and within date (date means removed), with
  the regression fitted on training origins;
* the self-attention weight and the attention entropy.

Usage:
    python scripts/study3_contrast_variance.py --configs configs/study2_b1.yaml \
        --out outputs/study3_pilot/contrast_variance.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data import load_prepared
from src.study2.pipeline import load_study_config
from src.study3.attention_contrast import block_inputs, branches
from src.train_forecaster import load_forecaster
from src.utils import get_device, git_commit, sha256_file, utc_now, write_json

QUANTITIES = ["h", "a_full", "a_self", "delta", "peer"]
REGRESSED = ["a_full", "delta", "peer"]
RIDGE = 1e-8


class Moments:
    """Streaming sums for the variance split and the regressions on ``h``."""

    def __init__(self, d: int) -> None:
        self.dates = 0
        self.tokens = 0
        self.sum_mean = {q: np.zeros(d) for q in QUANTITIES}
        self.sum_mean_sq = {q: 0.0 for q in QUANTITIES}
        self.within = {q: 0.0 for q in QUANTITIES}
        self.gram = np.zeros((d + 1, d + 1))           # pooled design [1, h]
        self.gram_w = np.zeros((d, d))                 # within-date design
        self.cross = {q: np.zeros((d + 1, d)) for q in REGRESSED}
        self.cross_w = {q: np.zeros((d, d)) for q in REGRESSED}
        self.p_self: list[np.ndarray] = []
        self.entropy_sum = 0.0
        self.entropy_n = 0

    def update(self, br: Any) -> None:
        """Add one batch of branch tensors (shape [B, N, d])."""
        t = {q: getattr(br, q).double() for q in QUANTITIES}
        b, n, d = t["h"].shape
        self.dates += b
        self.tokens += b * n
        centred = {}
        for q, x in t.items():
            m = x.mean(1, keepdim=True)
            centred[q] = x - m
            self.sum_mean[q] += m.sum((0, 1)).cpu().numpy()
            self.sum_mean_sq[q] += float((m ** 2).sum())
            self.within[q] += float((centred[q] ** 2).sum())
        x = torch.cat([torch.ones(b, n, 1, dtype=torch.float64, device=t["h"].device), t["h"]], -1)
        x = x.reshape(-1, d + 1)
        xw = centred["h"].reshape(-1, d)
        self.gram += (x.T @ x).cpu().numpy()
        self.gram_w += (xw.T @ xw).cpu().numpy()
        for q in REGRESSED:
            self.cross[q] += (x.T @ t[q].reshape(-1, d)).cpu().numpy()
            self.cross_w[q] += (xw.T @ centred[q].reshape(-1, d)).cpu().numpy()
        self.p_self.append(br.p_self.mean(1).flatten().cpu().numpy())
        self.entropy_sum += float(br.entropy.sum())
        self.entropy_n += br.entropy.numel()

    def variance(self, q: str) -> tuple[float, float, float]:
        """Return (total sum of squares, between-date part, within-date part)."""
        n = self.tokens // self.dates
        mu = self.sum_mean[q] / self.dates
        between = n * (self.sum_mean_sq[q] - self.dates * float(mu @ mu))
        return between + self.within[q], between, self.within[q]

    def fit(self, q: str) -> tuple[np.ndarray, np.ndarray]:
        """Least-squares coefficients of ``q`` on ``[1, h]`` and on within-date ``h``."""
        eye, eye_w = np.eye(len(self.gram)), np.eye(len(self.gram_w))
        beta = np.linalg.solve(self.gram + RIDGE * np.trace(self.gram) / len(eye) * eye, self.cross[q])
        beta_w = np.linalg.solve(self.gram_w + RIDGE * np.trace(self.gram_w) / len(eye_w) * eye_w,
                                 self.cross_w[q])
        return beta, beta_w

    def r2(self, q: str, beta: np.ndarray, beta_w: np.ndarray) -> tuple[float, float]:
        """R-squared of fixed coefficients on these rows, pooled and within date."""
        total, _, within = self.variance(q)
        mu = self.sum_mean[q] / self.dates
        yy = total + self.tokens * float(mu @ mu)      # uncentred sum of squares
        rss = yy - 2 * float((beta * self.cross[q]).sum()) + float((beta * (self.gram @ beta)).sum())
        rss_w = within - 2 * float((beta_w * self.cross_w[q]).sum()) \
            + float((beta_w * (self.gram_w @ beta_w)).sum())
        return 1 - rss / total, 1 - rss_w / within


@torch.no_grad()
def collect(model: Any, windows: torch.Tensor, device: torch.device, batch: int) -> list[Moments]:
    """Accumulate moments for every block over the given input windows."""
    d = model.embedding.out_features
    out = [Moments(d) for _ in model.blocks]
    for start in range(0, len(windows), batch):
        x = windows[start:start + batch].to(device)
        for l, h in enumerate(block_inputs(model, x)):
            out[l].update(branches(model.blocks[l].attention, h))
    return out


def run_config(config: str, device: torch.device, batch: int) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Analyse every seed of one Study 2 run; returns table rows and checkpoint hashes."""
    cfg = load_study_config(config)
    run = cfg.get("reuse_run") or cfg["run_name"]
    prep = load_prepared(cfg["data"]["processed_dir"])
    rows: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for seed in cfg["seeds"]:
        path = Path("outputs") / run / "checkpoints" / f"forecaster_itransformer_seed{seed}.pt"
        hashes[str(path)] = sha256_file(path)
        model, _ = load_forecaster(str(path), device)
        if model.self_only:
            raise RuntimeError("Expected the full model, found a self-only model.")
        stats = {s: collect(model, prep.windows(prep.origins[s]), device, batch) for s in ("train", "val")}
        for l in range(len(model.blocks)):
            fits = {q: stats["train"][l].fit(q) for q in REGRESSED}
            for split in ("train", "val"):
                m = stats[split][l]
                p = np.concatenate(m.p_self)
                n = m.tokens // m.dates
                for q in QUANTITIES:
                    total, between, _ = m.variance(q)
                    r2, r2_w = m.r2(q, *fits[q]) if q in REGRESSED else (np.nan, np.nan)
                    rows.append({
                        "run": run, "seed": seed, "block": l + 1, "split": split, "quantity": q,
                        "n_dates": m.dates, "n_industries": n,
                        "variance_per_token": total / m.tokens,
                        "date_common_share": between / total,
                        "r2_from_own_h_pooled": r2, "r2_from_own_h_within_date": r2_w,
                        "self_weight_mean": float(p.mean()),
                        "self_weight_p05": float(np.quantile(p, 0.05)),
                        "self_weight_p95": float(np.quantile(p, 0.95)),
                        "uniform_weight": 1.0 / n,
                        "entropy_over_log_n": m.entropy_sum / m.entropy_n / float(np.log(n)),
                    })
        assert hashes[str(path)] == sha256_file(path)
    return rows, hashes


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--out", default="outputs/study3_pilot/contrast_variance.csv")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    device = get_device("auto")
    rows: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for config in args.configs:
        r, h = run_config(config, device, args.batch)
        rows += r
        hashes.update(h)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    write_json(out.with_suffix(".meta.json"), {
        "written": utc_now(), "commit": git_commit(), "configs": args.configs,
        "splits_read": ["train", "val"], "checkpoints_sha256": hashes,
    })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
