"""Export the activation of one SAE feature and a concept proxy over the validation and test dates.

Descriptive only: nothing is fitted or selected. Reading the test split requires --unlock-test.

Usage: python scripts/exploratory/feature_timeseries.py --config configs/study2_b4.yaml --unlock-test
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.study2.analysis import features  # noqa: E402
from src.study2.pipeline import Ctx, load_study_config  # noqa: E402


def main() -> None:
    """Write one row per date and industry with the concept value and the feature activation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--site", default="block2.output")
    parser.add_argument("--feature", type=int, default=362)
    parser.add_argument("--concept", default="T1")
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()

    ctx = Ctx(load_study_config(args.config), args.config, unlocked=args.unlock_test)
    splits = ["val", "test"] if args.unlock_test else ["val"]
    frames = []
    for split in splits:
        idx = ctx.origins(split)
        z = features(ctx, ("itransformer", ctx.primary, args.site, "sae"), split)[:, :, args.feature]
        concept = ctx.proxies[args.concept][idx]
        dates = pd.to_datetime(ctx.prep.dates[idx])
        rhos = []
        for i, name in enumerate(ctx.prep.industries):
            ok = np.isfinite(concept[:, i])
            rho = spearmanr(z[ok, i], concept[ok, i]).statistic if z[ok, i].std() > 0 else np.nan
            rhos.append(rho)
            frames.append(pd.DataFrame({"date": dates, "split": split, "industry": name,
                                        "concept": concept[:, i], "activation": z[:, i]}))
        print(f"{split}: dates {len(idx)}, active share {float((z > 0).mean()):.3f}, "
              f"mean within-industry Spearman {np.nanmean(rhos):.3f}")
    out = ctx.run_dir / "tables" / f"feature_timeseries_{args.concept}_{args.feature}.csv"
    pd.concat(frames).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
