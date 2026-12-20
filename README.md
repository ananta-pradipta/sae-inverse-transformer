# Sparse Autoencoders for Interpreting Inverted Time-Series Transformers

This repository contains the code, configurations, pre-registration records, and report source for a controlled study of sparse autoencoder (SAE) features in an inverted time-series Transformer (iTransformer).

An iTransformer reads 60 days of daily returns for the Fama-French 49 industry portfolios and forecasts the relative 20-day volatility of each industry. Top-K SAEs decompose its variate-token activations. Three controls test whether the sparse features are interpretable and whether the model uses them:

- a **no-cross-attention model**, in which each industry sees only its own history, as a control for cross-industry information;
- **random directions of the same size** as a reference for every feature intervention;
- **eight tests registered before the test period (2021 to 2025) was read**, evaluated once with Holm correction.

![Overview of the method](assets/overview.png)

*(a) The iTransformer with the two SAE sites and the attention permitted in the full model and in the no-cross-attention model. (b) The calendar splits of the main experiment and the two walk-forward folds.*

## Research questions

| ID | Research question |
|---|---|
| RQ1: Sparse feature discovery | Can an SAE replace the dense variate-token activations of an iTransformer without changing its forecasts? |
| RQ2: Semantic interpretability | Can a few SAE features read financial concepts from an industry's own history and concepts that need other industries? |
| RQ3: Functional validation | Does the model use these features when it forecasts? |

Concepts: T1 volatility level, T2 downside share, T3 shock concentration (own history); C1 market-wide volatility, C2 industry-group volatility (other industries).

## Main results

All numbers are measured on the test period, 2021 to 2025, for the primary seed.

- **The SAE preserves the forecasts.** Replacing the block 2 activation by its SAE reconstruction raises the forecast error by 2.0%.
- **Four SAE features read two of three own-history concepts.** The volatility level scores 0.363 and the downside share scores 0.616, against a registered threshold of 0.30. Shock concentration is not readable by any method.
- **Cross-industry concepts are detectable and below the registered threshold.** The difference between the full model and the no-cross-attention model is 0.093 for market-wide volatility and 0.076 for industry-group volatility, against a threshold of 0.10. With the whole SAE code the difference is 0.222.
- **The model uses one volatility feature.** Removing it changes the forecasts about ten times more than a random direction of the same size. The other selected features have about the effect of a random direction.
- **Principal components are a competitive basis.** Four principal components read most concepts as well as or better than four SAE features.
- **Attention across industries is close to averaging.** Between 94% and 98% of the variance of the attention output is shared by all industries on a date, and cross-industry information is spread over many features of the residual stream.

Five of the eight registered tests are supported.

| Test | Quantity | Estimate | 95% interval | Holm p | Decision |
|---|---|---|---|---|---|
| H2a T1 | score, threshold 0.30 | 0.363 | 0.292 to 0.409 | 0.004 | supported |
| H2a T2 | score, threshold 0.30 | 0.616 | 0.580 to 0.645 | 0.004 | supported |
| H2a T3 | score, threshold 0.30 | 0.022 | -0.006 to 0.049 | 0.066 | unsupported |
| H2b C1 | full minus control, threshold 0.10 | 0.093 | -0.014 to 0.172 | 0.027 | detectable but weak |
| H2b C2 | full minus control, threshold 0.10 | 0.076 | 0.014 to 0.121 | 0.009 | detectable but weak |
| H3a | ablation minus random | 0.0050 | 0.0047 to 0.0052 | 0.004 | supported |
| H3b T1 | signed steering response | 0.694 | 0.653 to 0.726 | 0.004 | supported |
| H3b C1 | signed steering response | 0.033 | 0.029 to 0.037 | 0.004 | supported |

![Readout scores on the test period](assets/study2_readouts.png)

*Readout scores on the test period: (a) own-history concepts from four coordinates of each basis at block 1, and (b) the conditional score of market-wide volatility at block 2 for different readout sizes.*

![Interventions and attention](assets/analysis.png)

*(a) Forecast change under ablation of each selected feature relative to random directions (test). (b) Share of variance common to all industries on a date at block 2 (validation). (c) Conditional score of market-wide volatility at block 2 with attention on and masked (test).*

![Volatility level and feature activation over time](assets/feature_timeseries.png)

*Volatility level (T1) and activation of SAE feature 362 at block 2 over the validation and test periods, for the industry with the median validation correlation. The feature switches on in periods of high volatility. This figure is descriptive and was made after the registered evaluation.*

Forecast error (mean squared error on relative log volatility, test period, seed 42):

| Model | Error |
|---|---|
| Full model | 0.0472 |
| No-cross-attention model | 0.0803 |
| Persistence | 0.0642 |
| Linear, own history | 0.0806 |
| Linear, own history and market averages | 0.0453 |

The full model uses information from other industries. It is not a stronger forecaster than a linear model with market averages, and the study makes no claim about forecasting quality.

## Where to find things

| Path | Content |
|---|---|
| `drafts/paper_neurips.tex` | report source; figures in `drafts/figures/`, built by `scripts/make_report_figures.py` |
| `preregistration/protocol_v2.md` | registered protocol of the reported experiment |
| `preregistration/amendments.md` | amendments, with dates and reasons |
| `results/experiment_log.md` | log of every run |
| `src/study2/`, `configs/study2*.yaml` | the reported experiment (relative volatility target) |
| `src/models/` | iTransformer with named sites, Top-K SAE, PCA and dense autoencoder baselines |
| `src/interventions.py`, `src/statistics.py` | feature interventions; Spearman scores, moving-block bootstrap, Holm correction |
| `src/pipeline.py`, `configs/main.yaml`, `preregistration/protocol.md` | first registered design (five-day volatility level), closed at the validation stage before its test period was read |
| `src/study3/`, `configs/study3/` | exploratory work on co-movement targets (validation only, not part of the report) |
| `scripts/wulver/` | Slurm batch files |
| `tests/` | unit tests |

## Setup

```bash
python3 -m venv --system-site-packages .venv   # or a fresh venv plus: pip install torch
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

## Pipeline

The reported experiment runs in stages. Each stage is cached on a hash of the configuration sections it depends on and fails clearly when a prerequisite is missing.

```bash
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage prepare      # download, parse, audit, concepts
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage forecast     # reference forecasts, both models, forecast gate
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage extract      # training and validation activations
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage sae          # SAEs, PCA, dense autoencoder
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage select       # validation-only feature selection
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage diagnostics  # validation-only diagnostics
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage test --unlock-test
python -m src.study2.pipeline --config configs/study2_b4.yaml --stage report
```

`configs/smoke.yaml` and `configs/study2_smoke.yaml` run the same stages on synthetic data; their outputs are not evidence.

### Approval gates

Three gates protect the held-out data: the protocol must be approved before feature selection, the forecast gate before activations are extracted, and the frozen feature manifest before the test stage. An approval stores the SHA-256 of the approved file, the hashes of the configuration files and the raw data file, the time, and the Git commit in `preregistration/`. Approval is refused while the code, the configurations, or the protocol have uncommitted changes, and a gate closes again if an approved file changes.

## Data

Kenneth R. French Data Library, 49 Industry Portfolios (daily, value-weighted), 1990 to 2025. The raw file is downloaded once to `data/raw/` with its SHA-256 and retrieval date. Data, model checkpoints, activations, and output tables are not stored in the repository; the pipeline regenerates them.

## License

MIT. See `LICENSE`.
