# Experiment log

Newest first. One entry per run: date, config path, git commit, seed(s), Wulver job id, headline metrics, notes.

## 2026-12-01: Phase P0 (skeleton, smoke pipeline, data audit)

No model has been trained on real data. Nothing below is a research result.

- **Unit tests:** `.venv/bin/python -m pytest -q`, 29 passed (local).
- **Smoke run:** `python -m src.pipeline --config configs/smoke.yaml --stage smoke`, synthetic data, seeds 42 and 123, local CPU, all stages completed including the nine-test Holm family and both negative controls. Outputs in `outputs/smoke/` (not tracked). NOT EVIDENCE.
- **Real data preparation:** `python -m src.pipeline --config configs/main.yaml --stage prepare` (local).
  - Raw file SHA-256 `b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520`, retrieved 2026-12-01, vintage "202609 CRSP database".
  - Study period 1990-01-02 to 2025-12-31: 9,067 trading days, 49 industries, 0 missing returns.
  - Forecast origins: train 6,992; validation 751; test 1,250. No window lost to missing data.
  - All five concept proxies defined on every eligible token row in every split.
  - Training-split autocorrelation, mean across industries: absolute returns 0.25 / 0.27 / 0.21 at lags 1 / 5 / 20; squared returns 0.20 / 0.24 / 0.16.
- **Pending gate:** researcher review and approval of `preregistration/protocol.md`.

## 2026-12-02: Concept and research question update

No model has been trained on real data. Nothing below is a research result.

- T2 changed from volatility acceleration to directional momentum; RQ3 renamed Functional Validation; carried-forward review items implemented (see `docs/CHANGELOG_2026-12-02.md`).
- **Unit tests:** 37 passed (local).
- **Smoke run:** rerun from scratch under the revised registry, synthetic data, all stages completed; five primary concepts, nine confirmatory tests. NOT EVIDENCE.
- **Real data:** `prepare` rerun to regenerate proxies; T2 defined on every token row in every split (train 342,608; validation 36,799; test 61,250). Only counts were inspected.
- **Pending gate:** researcher review and explicit authorisation of `preregistration/protocol.md`. Not approved.

## 2026-12-02: Protocol registered

- `preregistration/protocol.md` approved by the researcher at 2026-12-02T00:45:28Z, SHA-256 `c2dc0573...6180d`, implementation commit `c1ea753`. The `select` gate is open for the main configuration.
- Still no model trained on real data. Next: Phase P1 (baselines, forecasters, validation-only readiness gate) on Wulver, pending the researcher's go-ahead.

## 2026-12-02: Phase P1, forecasting prerequisite (train and validation only)

- Command: `python -m src.pipeline --config configs/main.yaml --stage forecast`; config `configs/main.yaml`; code commit `27fd0a6`; local GPU; wall time 1 min 30 s; log `logs/p1_forecast.log`. Test split not touched.
- Default hyperparameters; the tuning grid was not used. EWMA lambda 0.94 chosen on validation.
- Validation (2018 to 2020, 751 origins), decimal five-day RMS return:

| Model | Seed | RMSE | MAE | OOS R2 vs persistence |
|---|---|---|---|---|
| Persistence (5-day) | | 0.009603 | 0.006255 | 0.000 |
| Historical volatility (20-day) | | 0.010101 | 0.006298 | -0.106 |
| EWMA (0.94) | | 0.009795 | 0.006250 | -0.040 |
| HAR | | 0.009080 | 0.005856 | 0.106 |
| iTransformer | 42 | 0.009126 | 0.005991 | 0.097 |
| iTransformer | 123 | 0.009028 | 0.005740 | 0.116 |
| iTransformer | 456 | 0.008999 | 0.005564 | 0.122 |
| MLP (no attention) | 42 | 0.009429 | 0.005994 | 0.036 |
| MLP (no attention) | 123 | 0.009407 | 0.005835 | 0.040 |
| MLP (no attention) | 456 | 0.009436 | 0.005909 | 0.034 |

- iTransformer validation RMSE: mean 0.009051, SD 0.000067 across seeds. MLP: mean 0.009424, SD 0.000015.
- **Readiness gate: passed** (primary seed 0.009126 below persistence 0.009603).
- Notes: the primary seed is 0.5% worse than HAR on validation RMSE; seeds 123 and 456 are 0.6% and 0.9% better. The iTransformer is on par with HAR, not clearly better. It beats the attention-free MLP on every seed (about 4% lower RMSE). Neural checkpoints are selected by early stopping on this same validation set, so their validation numbers are slightly optimistic relative to HAR. Epochs run: 15 to 19 (iTransformer), 13 to 15 (MLP).
- **Pending gate:** researcher approval of `outputs/main/forecast_readiness.json` before activation extraction.

## 2026-12-02: Phase P2, activation extraction and sparse autoencoders (train and validation only)

- Forecast readiness gate approved by the researcher (commit `a4139a4`).
- Commands: `--stage extract` then `--stage sae`; config `configs/main.yaml`; local GPU; wall time 15 min 8 s; log `logs/p2_sae.log`. Test split not touched. No concept association computed.
- 32 Top-K SAEs (seed 42: five sites by K in {4, 8, 16, 32}; seeds 123 and 456: five sites at K = 8; MLP seed 42: two sites at K = 8), 15 dense autoencoders, PCA at every site. Early stopping ended every SAE run between 15 and 29 epochs.
- Validation, iTransformer seed 42 (reconstruction R2 relative to the training mean; relative RMSE change when the site is replaced by its reconstruction):

| Site | K=4 R2 | K=8 R2 | K=16 R2 | K=32 R2 | K=8 RMSE change | K=32 dead ratio |
|---|---|---|---|---|---|---|
| embedding | 0.485 | 0.628 | 0.763 | 0.956 | -0.7% | 63.7% |
| block1.post_attention | 0.477 | 0.612 | 0.741 | 0.927 | +7.5% | 50.4% |
| block1.output | 0.500 | 0.630 | 0.752 | 0.927 | -0.4% | 43.2% |
| block2.output | 0.499 | 0.619 | 0.740 | 0.906 | +0.5% | 5.7% |
| block3.output | 0.550 | 0.653 | 0.766 | 0.912 | +2.8% | 5.3% |

- K = 8 on the replication seeds: R2 0.62 to 0.68 at every site; RMSE change +0.6% to +2.7% except `block1.post_attention` (+11.1% seed 123, +14.8% seed 456). Realised L0 equals K everywhere; no dead features at K = 4, 8, 16 (one at K = 4, embedding).
- PCA, seed 42: 8 components give R2 0.27 to 0.45; 32 components give 0.74 to 0.79. The embedding is exactly reconstructed by 64 components, as expected for a linear map of 60 inputs (rank at most 60).
- Dense autoencoder (512 ReLU units, mean L0 327 to 413): R2 above 0.998, no forecast change. It is not sparse.
- **Consequence for H1:** no contextual site reaches validation R2 of 0.80 at K = 8, so under the registered rule the confirmatory H1 site will be the fallback `block3.output` (validation R2 0.653, RMSE change +2.8%). H1 is on course to be unsupported on the reconstruction criterion while meeting the forecast-preservation criterion.

## 2026-12-02: Phase P3, validation-only candidate selection

- Command: `python -m src.pipeline --config configs/main.yaml --stage select`; config `configs/main.yaml`; local GPU; wall time 9 min 2 s; log `logs/p3_select.log`. Test split not touched. All numbers below are validation selection scores (mean within-industry Spearman correlation, 2018 to 2020), not held-out results, and are optimistic by construction.
- First attempt crashed on a device error before writing any output; fixed in code only (amendment A1 in `preregistration/amendments.md`). Unit tests: 37 passed.
- Outputs: `outputs/main/selection/feature_selection_manifest.json`, `controls.npz`, `outputs/main/tables/feature_selection.csv`.
- Confirmatory candidates (iTransformer seed 42, Top-K SAE, K = 8):

| Test | Site | Concept | Feature | Sign | Validation score |
|---|---|---|---|---|---|
| H2a | embedding | T1 | 211 | +1 | 0.118 |
| H2a | embedding | T2 | 94 | -1 | -0.236 |
| H2a | embedding | T3 | 94 | +1 | 0.223 |
| H2b, H3a, H3b | block1.output | T1 | 178 | +1 | 0.464 |
| H3a | block1.output | T2 | 117 | -1 | -0.202 |
| H3a | block1.output | T3 | 178 | +1 | 0.442 |
| H2b, H3a | block1.output | C1 | 178 | +1 | 0.396 |
| H2b, H3a | block1.output | C2 | 178 | -1 | -0.300 |
| H2c | block1.post_attention | C1 | 178 | +1 | 0.120 |
| H2c | block1.post_attention | C2 | 4 | -1 | -0.092 |
| H2c | embedding | C1 | 48 | +1 | 0.064 |
| H2c | embedding | C2 | 62 | -1 | -0.051 |

- H1 site: `block3.output` by the fallback rule (no contextual site qualified on validation).
- Observations that bear on interpretation (none changes a registered rule):
  1. One feature carries four concepts. At `block1.output`, feature 178 is selected for T1, T3, C1, and C2 (active on 12.2% of rows). The same pattern holds on seeds 123 and 456 (one feature for four or five concepts) and at `block2.output` and `block3.output`. The C1 and C2 associations are therefore most plausibly a volatility-level feature, as anticipated in protocol limitation 6; the selectivity matrix and the conditional association will decide. H3a effectively intervenes on two distinct features, not five.
  2. C2 is negatively oriented at every site and seed. The feature rises when within-group minus outside-group correlation falls, which is what a volatility or market-stress feature would do. A supported H2b for C2 would not show an industry-group feature.
  3. T1 at the embedding is below the practical threshold already on validation (0.118 against 0.20; 0.114 and 0.097 on the replication seeds). T2 and T3 are marginal (0.236, 0.223) and share feature 94. H2a is unlikely to be fully supported.
  4. The SAE does not give the strongest validation association at any site. At `block1.output`, T1: SAE 0.464, raw neuron 0.430, dense autoencoder 0.581, PCA 0.721 (absolute values); C1: 0.396, 0.330, 0.465, 0.581. At the embedding, T1: SAE 0.118, raw 0.119, dense 0.211, PCA 0.205. The mandatory secondary comparison is on course to be unfavourable to the SAE against PCA and the dense autoencoder.
  5. The attention-free MLP shows a stronger C1 score at `block1.output` than the iTransformer (0.524 against 0.396), although it cannot see other industries. C1 association is therefore not evidence of learned cross-variable structure.
  6. H2c differences on validation are positive but small (C1 0.120 against 0.064; C2 0.092 against 0.051).
- **Pending gate:** researcher approval of `outputs/main/selection/feature_selection_manifest.json` (`--stage approve --gate manifest`), then explicit authorisation of the single test evaluation (`--stage test --unlock-test`). Neither has been done.

## 2026-12-10: Exploratory diagnostics on existing train and validation artefacts (not confirmatory)

- Purpose: answer the researcher's questions on capacity, folds, concepts, and objective. Scripts: `scripts/exploratory/diag_geometry_concepts.py`, `scripts/exploratory/diag_sae_code_by_k.py`. No training, no test access, no change to any registered rule. Run locally on cached arrays (light NumPy only; a deviation from the Wulver-only directive, disclosed to the researcher). All correlations are mean within-industry Spearman on validation (2018 to 2020) and are exploratory.
- Activation geometry (iTransformer seed 42): participation ratio 42.7 (embedding), 41.1 (`block1.output`), 25.3 (`block3.output`) of 128; components for 90% of variance: 42 to 53; first component 4% to 14% of variance. The representation is dense and high-rank, so low reconstruction R2 at K = 8 is expected and is not evidence of low SAE capacity.
- Linear probes (ridge, fitted on train, scored on validation) against the best single SAE feature at K = 8: embedding T2 0.998 against 0.236; `block1.output` T1 0.834 against 0.464, T3 0.664 against 0.442, C1 0.553 against 0.396. Embedding T1 linear probe 0.268 (a linear map of returns cannot carry a quadratic quantity).
- A linear probe on all 512 SAE latents recovers the concepts (`block1.output`, K = 8: T1 0.827, T2 0.736, T3 0.715, C1 0.521; embedding, K = 8: T1 0.887). The information is retained by the code but distributed over many features. Maximum feature activation rate at K = 8 is 5% to 12%. Best single feature for T1 at `block1.output` rises with K: 0.392 (K = 4), 0.464 (8), 0.550 (16), 0.683 (32).
- Concept collinearity (train / validation): T1 with T3 0.72 / 0.70; T1 with C1 0.28 / 0.59; C1 with C2 -0.27 / -0.62; T1 with C2 +0.20 / -0.33 (sign flips between splits).
- Target: the cross-sectional date mean explains 54% (train) and 67% (validation) of the variance of the log target.
- Forecast: a linear regression on own heterogeneous autoregressive terms (1, 5, 22, 60 day) explains 65% to 68% of the validation variance of the iTransformer forecast (75% to 76% for the attention-free MLP); adding market-mean terms gives 74% to 77% (81% to 84%).
- Interpretation (exploratory): the weak RQ1 and RQ2 validation numbers are mainly a mismatch between sparse single-feature analysis and dense, continuous, collinear concepts in a task dominated by one volatility factor; not mainly a capacity limit.

## 2026-12-10: Exploratory checks prompted by the external research memo (not confirmatory)

- Script: `scripts/exploratory/diag_candidate_concepts.py`. Training period only (1990 to 2017); no model, no validation or test rows. Run locally (light NumPy).
- Prediction drift under SAE replacement (existing `sae_metrics.csv`, validation, seed 42): root mean squared difference between spliced and clean forecasts, as a share of the clean forecast RMSE, is 21% to 60% at K = 8 (embedding 38%, `block1.post_attention` 60%, `block1.output` 31%, `block2.output` 24%, `block3.output` 21%) and 7% to 14% at K = 32. A near-zero change in aggregate RMSE therefore hides substantial changes in individual forecasts at K = 8.
- Candidate Study 2 proxies, mean within-industry Spearman with trailing 20-day volatility: downside fraction 0.16, shock concentration 0.01, beta to the leave-one-out market 0.35, correlation with the leave-one-out market 0.28, residual group contrast 0.35. For comparison, the registered T3 against T1 is 0.72.
- Value of cross-industry context for candidate 20-day targets (pooled linear predictors, fitted on the first four fifths of the training period, R2 on the last fifth): log volatility 0.566 from own volatility history and 0.564 after adding market volatility history; relative log volatility (minus the cross-sectional mean) 0.322 and 0.633; Fisher-transformed correlation with the leave-one-out market -0.041 from own volatility history, -0.020 with market volatility, 0.345 after adding the trailing 60-day correlation.
- Reading (exploratory): the level-of-volatility target gives other industries no linear incremental value, which is consistent with the attention-free control being close to the iTransformer; the two relational targets do.

## 2026-12-10: Study 2 (protocol version 2), prepare and forecast stages; readiness gate failed on real data

- Protocol version 2 approved by the researcher 2026-12-10T10:13:38Z (commit `9db3514`, record `875dbc6`). Wulver job 1768486 (`sweep-1`, a100_20g, 22 min 34 s, exit 0): `python -m src.study2.pipeline --stage prepare` then `--stage forecast` for `configs/study2.yaml`, `study2_fold1.yaml`, `study2_fold2.yaml`, `study2_synth_a.yaml`, `study2_synth_b.yaml`. Log `logs/wulver/sweep-1.1768486.out`. Train and validation only; test not read.
- Target: 20-day relative log volatility. Validation mean squared error (MSE), main split (2018 to 2020):

| Model | Validation MSE | R2 against zero forecast |
|---|---|---|
| Zero forecast | 0.0924 | 0.000 |
| Persistence | 0.0645 | 0.302 |
| Linear, own history | 0.0886 | 0.041 |
| Linear, with market averages | 0.0455 | 0.507 |
| iTransformer (seeds 42, 123, 456) | 0.0835, 0.0836, 0.0837 | 0.096, 0.095, 0.094 |
| Twin, self-only attention | 0.0936, 0.0931, 0.0932 | -0.013, -0.008, -0.009 |

- **Readiness gate: failed** on the main split and on both folds (full model worse than persistence), after the permitted tuning grid (chosen: learning rate 3e-4, dropout 0.1, weight decay 1e-3). **Context gate: passed** (relative MSE reduction of the full model over the twin 10.7%, 10.2%, 10.2% by seed; fold 1 22.2%; fold 2 30.1%).
- Simulated controls behaved as designed: with a common factor (condition A) both gates pass (context gain 17.9%; iTransformer 0.0973 against 0.0953 for the context-aware linear model); without one (condition B) the context gate fails (gain 0.4%).
- Diagnosis (training and validation data, no model): 37% (train) and 34% (validation) of the target's variance is a permanent industry level (the training-period mean of the target by industry ranges from -0.41 to 0.65). Inputs are standardised per industry and the model has no industry identity, so this component is invisible to both networks but visible to persistence and the linear baselines, which use unscaled log volatility. The simulated panels have no permanent level differences, which is why readiness passes there.
- Status: paused for a researcher decision, as the protocol requires. No activation has been extracted and no SAE trained. Proposed amendment B1 (not applied): standardise inputs with one pooled training scale so that the level is visible to the networks.

## 2026-12-10: Study 2 under amendment B1 (pooled input scaling), folds and simulated controls, forecast stage

- Amendment B1 decided by the researcher 2026-12-10T10:45Z. Wulver job 1768533 (`sweep-2`, 6 min 21 s, exit 0): prepare and forecast for `configs/study2_b1_fold1.yaml`, `study2_b1_fold2.yaml`, `study2_b1_synth_a.yaml`, `study2_b1_synth_b.yaml` (secondary runs, seed 42). Log `logs/wulver/sweep-2.1768533.out`. The main split under B1 has not been run; it awaits the researcher's authorisation to record the approval for `configs/study2_b1.yaml`.
- Validation MSE, default hyperparameters (no tuning grid needed on the folds):

| Run | Persistence | Linear, own | Linear, context | iTransformer | Twin | Readiness | Context gain |
|---|---|---|---|---|---|---|---|
| Fold 1 (validate 2004 to 2006) | 0.0577 | 0.0727 | 0.0424 | 0.0436 | 0.0712 | passed | 38.8% |
| Fold 2 (validate 2011 to 2013) | 0.0387 | 0.0629 | 0.0272 | 0.0278 | 0.0676 | passed | 58.8% |
| Simulated A (common factor) | 0.1302 | 0.1172 | 0.0953 | 0.0968 | 0.1184 | passed | 18.2% |
| Simulated B (no common factor) | 0.1193 | 0.0895 | 0.0887 | 0.0890 | 0.0893 | passed | 0.3% (context gate fails, as designed) |

- Reading: with the level visible, the iTransformer is within 2% to 3% of the context-aware linear model and the twin is close to the own-history linear model. The diagnosis behind B1 is supported on the folds. Under the registered scaling the same folds gave iTransformer 0.0827 and 0.0610.

## 2026-12-10: Study 2 under amendment B1, main split, forecast stage: both gates passed

- Approval for `configs/study2_b1.yaml` recorded on the researcher's authorisation (commit `514fba4`). Wulver job 1768553 (`sweep-3`, 1 min 30 s, exit 0): prepare and forecast. Log `logs/wulver/sweep-3.1768553.out`. Origins: train 6,977, validation 736, test 1,235 (test not read). Default hyperparameters; tuning grid not used.
- Validation MSE (2018 to 2020): zero 0.0924; persistence 0.0645; linear own history 0.0886; linear with market averages 0.0455; iTransformer 0.0468, 0.0470, 0.0476 (seeds 42, 123, 456; R2 against zero 0.493, 0.492, 0.484); twin 0.0863, 0.0836, 0.0863.
- **Readiness gate: passed** (primary seed 0.0468 below persistence 0.0645). **Context gate: passed** (relative MSE reduction over the twin 45.7%, 43.8%, 44.8%; mean 44.8% against the 5% threshold).
- The iTransformer is 2.9% worse than the context-aware linear model on validation MSE (primary seed). Neural checkpoints are early-stopped on this validation set, so their numbers are slightly optimistic.
- **Pending gate:** researcher approval of `outputs/study2_b1/gates.json` before activation extraction.

## 2026-12-10: Study 2 (B1), main split: extraction, SAEs, K rule, readouts, manifest (train and validation only)

- Forecast gate approved by the researcher (commit `db6ae70`). Wulver job 1768569 (`sweep-4`): `extract`, `sae`, `select` for `configs/study2_b1.yaml` (finished 12:00 UTC, 47 minutes for the three stages); the fold and simulated-control configurations follow in the same job. Test not read. Amendment B2 (speed-only code change) applies to the stages after the main-split `select`.
- K rule (validation, `block2.output`, full model, seed 42): normalised prediction drift 0.463 (K = 8), 0.380 (K = 16), 0.161 (K = 32); limit 0.25; **K = 32 selected**. At K = 32 and that site: reconstruction R2 0.922, relative MSE degradation 3.3%, dead-feature ratio 31% (26% to 69% across sites despite the auxiliary loss).
- Validation readout scores (review only; rankings and readouts are fitted on training rows). Mean within-industry Spearman; C1 and C2 conditional on T1, T2, T3:

| Concept (site) | SAE k=1 | SAE k=4 | SAE whole code | PCA k=4 | Full activation | Twin SAE k=4 | Twin full activation |
|---|---|---|---|---|---|---|---|
| T1 (`block1.output`) | 0.386 | 0.547 | 0.848 | 0.787 | 0.840 | 0.549 | 0.843 |
| T2 (`block1.output`) | 0.504 | 0.605 | 0.867 | 0.534 | 0.895 | 0.490 | 0.898 |
| T3 (`block1.output`) | 0.045 | 0.062 | 0.113 | 0.028 | 0.091 | 0.039 | 0.097 |
| C1 conditional (`block2.output`) | 0.176 | 0.094 | 0.423 | 0.296 | 0.595 | 0.209 | 0.229 |
| C2 conditional (`block2.output`) | 0.012 | 0.032 | 0.056 | 0.044 | 0.079 | -0.038 | -0.049 |

- Controls at `block2.output`, C1 conditional, whole code: untrained-model SAE 0.119; random dictionary 0.325; full model with attention masked at inference (same SAE and readout) 0.228, which equals the twin; own input window with squares 0.118.
- Layer profile of conditional C1 (SAE, k = 4), full / twin: embedding 0.044 / 0.037; `block1.post_attention` 0.075 / 0.037; `block1.output` 0.068 / 0.076; `block2.post_attention` 0.236 / 0.153; `block2.output` 0.094 / 0.209; `block3.output` 0.161 / 0.088.
- Replication seeds (SAE, k = 4): C1 conditional full 0.094, 0.056, 0.106 and twin 0.209, 0.150, 0.068; T1 full 0.547, 0.591, 0.764; T2 full 0.605, 0.613, 0.501.
- Intervention plan (top-ranked feature, sign): T1 362 (+), T2 216 (+), T3 206 (-), C1 206 (+), C2 362 (+). T1 and C2 share a feature, as do C1 and T3. Instrumentation controls pass (off-diagonal change 0.0 in the twin and at the final block).
- Prognosis on validation (not results): H2a on course for T1 and T2, not T3 (no representation, including the raw input, reads T3 above 0.14). H2b on course to be unsupported: the full activation separates the models clearly for C1 (0.595 against 0.229), but the four-feature SAE readout does not (0.094 against 0.209), and C2 is small everywhere.
- **Pending gate:** researcher approval of `outputs/study2_b1/selection/manifest.json` before the single test evaluation.

## 2026-12-10: Study 2 (B1), folds and simulated controls: extraction, SAEs, K rule, readouts (train and validation only)

- Wulver job 1768569 (`sweep-4`) failed after 1 h 0 min at the fold 2 `extract` stage with a disk write error (`OSError: 32714752 requested and 0 written`); the main split and fold 1 had completed. The B1 output folders were moved to `/project/hz79/adp232/itst-sae-outputs/` (symbolic links in `outputs/`) and the remaining stages were rerun as job 1768634 (`sweep-5`, 1 h 24 min, exit 0): fold 2, simulated A, simulated B, each `extract`, `sae`, `select`. Logs `logs/wulver/sweep-4.1768569.*`, `logs/wulver/sweep-5.1768634.*`. Test not read. Only tables, manifests, and gate files were pulled back locally; activations and checkpoints (about 15 GB) remain on Wulver.
- K rule (`block2.output`, seed 42), normalised drift at K = 8 / 16 / 32: fold 1 0.411 / 0.344 / 0.143; fold 2 0.384 / 0.323 / 0.141; simulated A 0.467 / 0.327 / 0.171; simulated B 0.513 / 0.422 / 0.234. K = 32 selected in every run (simulated B only just inside the 0.25 limit).
- Validation readout scores (review only; fitted on training rows; mean within-industry Spearman; C1 and C2 conditional on T1, T2, T3; temporal concepts at `block1.output`, cross-sectional at `block2.output`; seed 42):

| Run | Concept | SAE k=1 | SAE k=4 | SAE whole code | Random dictionary, whole | PCA k=4 | Full activation | Twin SAE k=4 | Twin full activation | Masked attention, whole code |
|---|---|---|---|---|---|---|---|---|---|---|
| Fold 1 | T1 | 0.125 | 0.192 | 0.618 | 0.558 | 0.383 | 0.669 | 0.452 | 0.672 | 0.622 |
| Fold 1 | T2 | 0.252 | 0.462 | 0.885 | 0.792 | 0.639 | 0.915 | 0.568 | 0.917 | 0.884 |
| Fold 1 | T3 | -0.017 | -0.004 | -0.012 | 0.008 | -0.001 | 0.011 | -0.015 | -0.013 | -0.013 |
| Fold 1 | C1 | 0.053 | 0.069 | 0.181 | 0.102 | 0.200 | 0.372 | -0.065 | 0.050 | -0.016 |
| Fold 1 | C2 | 0.071 | 0.132 | 0.034 | 0.021 | 0.081 | 0.099 | 0.018 | 0.013 | -0.018 |
| Fold 2 | T1 | 0.309 | 0.444 | 0.733 | 0.680 | 0.637 | 0.759 | 0.399 | 0.751 | 0.744 |
| Fold 2 | T2 | 0.385 | 0.535 | 0.848 | 0.756 | 0.570 | 0.875 | 0.485 | 0.874 | 0.850 |
| Fold 2 | T3 | 0.003 | 0.012 | 0.020 | 0.048 | 0.026 | 0.074 | 0.030 | 0.039 | 0.020 |
| Fold 2 | C1 | 0.104 | 0.011 | 0.234 | 0.182 | 0.126 | 0.368 | 0.050 | 0.110 | 0.040 |
| Fold 2 | C2 | 0.069 | 0.054 | 0.072 | 0.022 | 0.051 | 0.078 | 0.047 | 0.072 | 0.021 |
| Simulated A | T1 | 0.651 | 0.810 | 0.960 | 0.865 | 0.827 | 0.928 | 0.711 | 0.895 | 0.870 |
| Simulated A | T2 | 0.355 | 0.607 | 0.883 | 0.801 | 0.606 | 0.904 | 0.467 | 0.904 | 0.830 |
| Simulated A | T3 | 0.057 | 0.086 | 0.169 | 0.063 | 0.062 | 0.066 | 0.062 | 0.068 | 0.152 |
| Simulated A | C1 | 0.305 | 0.057 | 0.392 | 0.251 | 0.473 | 0.810 | -0.028 | -0.024 | 0.001 |
| Simulated A | C2 | 0.001 | -0.016 | -0.046 | -0.015 | -0.010 | -0.017 | 0.020 | -0.029 | -0.016 |
| Simulated B | T1 | 0.461 | 0.657 | 0.859 | 0.740 | 0.674 | 0.898 | 0.595 | 0.925 | 0.714 |
| Simulated B | T2 | 0.326 | 0.491 | 0.877 | 0.782 | 0.500 | 0.910 | 0.463 | 0.912 | 0.831 |
| Simulated B | T3 | 0.029 | 0.053 | 0.100 | 0.018 | 0.007 | 0.011 | 0.028 | 0.008 | 0.077 |
| Simulated B | C1 | 0.014 | 0.025 | 0.063 | 0.066 | 0.176 | 0.334 | 0.015 | 0.024 | 0.007 |
| Simulated B | C2 | 0.004 | 0.011 | 0.014 | 0.015 | -0.042 | -0.032 | 0.005 | 0.018 | 0.002 |

- Observations (validation, exploratory; none changes a registered rule):
  1. The positive control does not pass for the confirmatory statistic. In simulated A a common factor is planted and the full activation reads conditional C1 at 0.810 (twin -0.024), but the four-feature SAE readout gives 0.057 (threshold 0.10), below the single-feature readout (0.305). The H2b statistic at k = 4 therefore lacks power even when the structure is known to exist; an unsupported H2b on real data cannot be read as absence of cross-industry structure.
  2. The four-feature readout is not monotone in k for C1 (simulated A 0.305 to 0.057; fold 2 0.104 to 0.011; main split 0.176 to 0.094); the same holds for raw neurons in simulated A (0.233, 0.254, 0.125, 0.065). This points to instability of the train-fitted ranking and readout for the conditional concept, not only to the SAE.
  3. The negative control is only partly clean. In simulated B (no common factor, context gate failed) the full activation still reads conditional C1 at 0.334 (twin 0.024), because attention gives access to the other series whether or not they help the forecast. Decodability of C1 from the full activation is therefore not evidence that the model uses it; the sparse readouts are near zero there (0.025, whole code 0.063, equal to the random dictionary).
  4. Folds agree with the main split: conditional C1 is in the full activation (0.372, 0.368 against twin 0.050, 0.110) and partly in the whole SAE code (0.181, 0.234; random dictionary 0.102, 0.182), not in four features (0.069, 0.011). T3 is unreadable everywhere. T1 at k = 4 is weak in fold 1 (0.192, below the 0.30 threshold) where the twin gives 0.452.
  5. Masking attention at inference removes conditional C1 from the whole code in every run (fold 1 -0.016, fold 2 0.040, simulated A 0.001), which supports attention as the source.
- **Pending gate (unchanged):** researcher approval of `outputs/study2_b1/selection/manifest.json` before the single test evaluation.

## 2026-12-10: Amendment B3, simulated controls (validation scores; check of the amended conditional readout)

- Amendment B3 approved by the researcher 2026-12-10T14:30Z (commits `9c150ea`, `9d1e664`). Wulver job 1768804 (`sweep-6`, 32 min 7 s, exit 0): `--stage select` for `configs/study2_b3_synth_a.yaml` and `configs/study2_b3_synth_b.yaml`, which reuse the frozen forecasters, activations, and sparse autoencoders of `study2_b1_synth_a` and `study2_b1_synth_b`. Log `logs/wulver/sweep-6.1768804.out`. No real data in this job.
- Conditional C1 at `block2.output`, seed 42, registered rule (B1 outputs) against amended rule (B3), by readout size:

| Run, model, method | Rule | k=1 | k=2 | k=4 | k=8 | Whole |
|---|---|---|---|---|---|---|
| Simulated A, full, SAE | registered | 0.305 | 0.387 | 0.057 | 0.088 | 0.392 |
| Simulated A, full, SAE | amended | 0.305 | 0.387 | 0.439 | 0.478 | 0.584 |
| Simulated A, twin, SAE | amended | -0.035 | -0.038 | -0.028 | -0.017 | 0.017 |
| Simulated A, full, PCA | amended | 0.524 | 0.568 | 0.612 | 0.662 | 0.828 |
| Simulated A, full, raw neurons | amended | 0.233 | 0.262 | 0.332 | 0.402 | 0.828 |
| Simulated A, full, dense autoencoder | amended | 0.237 | 0.304 | 0.416 | 0.524 | 0.828 |
| Simulated A, full, random dictionary | amended | 0.147 | 0.181 | 0.222 | 0.263 | 0.478 |
| Simulated A, untrained model, SAE | amended | -0.047 | -0.034 | 0.002 | 0.031 | 0.067 |
| Simulated A, masked attention, SAE | amended | -0.049 | -0.045 | -0.042 | -0.039 | -0.038 |
| Simulated B, full, SAE | amended | 0.016 | 0.018 | 0.028 | 0.037 | 0.060 |
| Simulated B, twin, SAE | amended | 0.010 | 0.007 | 0.004 | 0.009 | 0.013 |

- H2b statistic (full minus twin, SAE, k = 4) on the controls: simulated A 0.467 (registered rule 0.085); simulated B 0.024 (registered rule 0.010). Threshold 0.10. The positive control is detected and the negative control is not.
- True planted factor in simulated A (conditional, SAE, full model): k = 4 from 0.020 to 0.328; whole code from 0.555 to 0.618; twin k = 4 0.201.
- Unchanged, as intended: every T1, T2, T3 score is identical to the B1 run (maximum absolute difference 0.0 over 906 rows per run); the intervention plan (top-ranked features and signs) is identical.
- Notes: (1) in simulated A the greedy rule selected the same four features as the registered ranking (353, 225, 392, 416), so the whole improvement there comes from fitting to the conditional target, not from the selection rule; (2) the SAE at k = 4 (0.439) exceeds the random dictionary (0.222) and the dense autoencoder (0.416) but not PCA (0.612).
- Reconstruction against error (whole-representation readout of conditional C1, full model): simulated A, reconstruction 0.570, error 0.570; simulated B, reconstruction 0.055, error 0.346 (full activation 0.338). Where context does not help the forecast, the context signal lies almost entirely in the part the SAE discards.
- Next: job 1768884 (`sweep-7`): `centred` and `select` on the main split and both folds.

## 2026-12-10: Amendment B3, main split and folds: centred baseline and amended conditional readouts (train and validation only)

- Wulver job 1768884 (`sweep-7`, 36 min 6 s, exit 0): `--stage centred` then `--stage select` for `configs/study2_b3.yaml`, `study2_b3_fold1.yaml`, `study2_b3_fold2.yaml` (frozen artefacts of `study2_b1*` reused; checkpoint hashes identical). Log `logs/wulver/sweep-7.1768884.out`. Test not read. One pass, as stated in B3; no rule was changed after the simulated-control check.
- Unchanged, as intended: every T1, T2, T3 score identical to the B1 runs (maximum absolute difference 0.0); intervention plan identical (T1 362, T2 216, T3 206, C1 206, C2 362 on the main split).
- Conditional scores at `block2.output`, SAE, k = 4, validation; registered rule (B1) against amended rule (B3):

| Run | Concept | Full, registered | Full, amended | Twin, registered | Twin, amended | H2b statistic, registered | H2b statistic, amended |
|---|---|---|---|---|---|---|---|
| Main, seed 42 (primary) | C1 | 0.094 | 0.201 | 0.209 | 0.194 | -0.115 | 0.007 |
| Main, seed 123 | C1 | 0.056 | 0.230 | 0.150 | 0.139 | -0.094 | 0.091 |
| Main, seed 456 | C1 | 0.106 | 0.273 | 0.068 | 0.084 | 0.038 | 0.189 |
| Fold 1 | C1 | 0.069 | 0.070 | -0.065 | -0.071 | 0.134 | 0.141 |
| Fold 2 | C1 | 0.011 | 0.137 | 0.050 | 0.054 | -0.039 | 0.083 |
| Main, seed 42 (primary) | C2 | 0.032 | 0.044 | -0.038 | -0.038 | 0.070 | 0.082 |
| Main, seed 123 | C2 | 0.040 | 0.055 | -0.030 | -0.028 | 0.070 | 0.083 |
| Main, seed 456 | C2 | 0.053 | 0.070 | -0.015 | -0.007 | 0.068 | 0.077 |
| Fold 1 | C2 | 0.132 | 0.081 | 0.018 | -0.004 | 0.114 | 0.085 |
| Fold 2 | C2 | 0.054 | 0.053 | 0.047 | 0.053 | 0.007 | 0.000 |

- Main split, primary seed, conditional C1 under the amended rule, by readout size (k = 1, 2, 4, 8, whole): full SAE 0.176, 0.165, 0.201, 0.266, 0.461; twin SAE 0.206, 0.168, 0.194, 0.199, 0.232; full PCA 0.287, 0.321, 0.366, 0.399, 0.631; full raw neurons 0.117, 0.187, 0.222, 0.297, 0.631; full dense autoencoder 0.146, 0.183, 0.272, 0.355, 0.631; random dictionary 0.058, 0.099, 0.104, 0.143, 0.370; untrained-model SAE 0.039, 0.052, 0.061, 0.056, 0.150; full model with attention masked at inference (same SAE and readout) 0.103, 0.075, 0.008, 0.068, 0.194; twin full activation 0.231; own input window 0.140.
- Layer profile of conditional C1 (SAE, k = 4, amended), full / twin, main split: embedding 0.031 / 0.040; `block1.post_attention` 0.076 / 0.049; `block1.output` 0.069 / 0.095; `block2.post_attention` 0.247 / 0.137; `block2.output` 0.201 / 0.194; `block3.output` 0.248 / 0.078.
- Reconstruction against error (whole-representation readout, conditional C1, full model): main 0.460 / 0.319 (full activation 0.631); fold 1 0.255 / 0.146 (0.415); fold 2 0.297 / 0.159 (0.419). Twin: reconstruction 0.230, error 0.039 (main). The SAE reconstruction keeps most, not all, of the linearly readable context signal.
- Centred independent baseline, validation MSE:

| Run | Twin | Independent network, centred | Linear own history, centred | iTransformer | Linear with market averages |
|---|---|---|---|---|---|
| Main, seed 42 | 0.0863 | 0.0553 | 0.0465 | 0.0468 | 0.0455 |
| Main, seeds 123, 456 | 0.0836, 0.0863 | 0.0524, 0.0549 | | 0.0470, 0.0476 | |
| Fold 1 | 0.0712 | 0.0487 | 0.0429 | 0.0436 | 0.0424 |
| Fold 2 | 0.0676 | 0.0307 | 0.0283 | 0.0278 | 0.0272 |

- Readings (validation, exploratory):
  1. On the primary seed of the main split the amended H2b statistic for C1 is 0.007, far below 0.10. The amended rule doubled the full model's score (0.094 to 0.201), but the twin's four-feature readout scores as much (0.194). H2b for C1 is on course to be unsupported on test. The replication seeds give 0.091 and 0.189 and the folds 0.141 and 0.083, so the statistic varies strongly with the trained network; the primary-seed value is the confirmatory one.
  2. The twin reaches about 0.2 because the market volatility state is partly inferable from an industry's own 60-day window beyond T1, T2, T3 (own input window 0.140; twin full activation 0.231), and a network trained without context has reason to encode that inference. The full model's four features, by contrast, carry almost no conditional C1 once attention is masked at inference (0.008). The masked contrast (0.193) and the whole-code contrast (0.461 against 0.232) both indicate attention-derived C1 content in the SAE code; neither is the registered statistic, and both are secondary.
  3. H2b for C2 is 0.082 on the primary seed (0.083, 0.077 on the others), below 0.10; on course to be unsupported or inconclusive.
  4. Mechanical centring accounts for most of the context gain. Centring the forecasts of an independent network recovers about 81% of the difference in validation MSE between the twin and the iTransformer on the main split (0.0863 to 0.0542 on average, against 0.0468 to 0.0476 for the iTransformer); the iTransformer remains about 13% better than that baseline (fold 1 10%, fold 2 9%). A centred pooled linear model on own history alone (0.0465) matches the iTransformer. The context gate therefore shows that the network performs the subtraction of the market level, which is the known computation the design relies on, and not that attention has learned richer cross-industry relationships.
- **Pending gate:** researcher approval of `outputs/study2_b3/selection/manifest.json` (amended rule; supersedes the unapproved `outputs/study2_b1/selection/manifest.json`) before the single test evaluation.

## 2026-12-10 (late): audit and validation-only diagnostics ahead of amendment B4 (draft)

- Context: the analyst's B4 plan (received 2026-12-10T22:09Z) asked for a targeted audit and inexpensive diagnostics before the unlock. Researcher's instruction "Ok go" (2026-12-10T22:15Z). Code commit `192ee39`; job sweep-8 (1769772, Wulver, 1 min 59 s, exit 0, no traceback), stage `diagnostics` on `study2_b3`, both folds, and both simulated controls. Train and validation rows only; nothing fitted; test unread. Amendment B4 itself is a draft awaiting approval; nothing below depends on it.
- Audit of the B3 selection rule: the signed text selects "on the residualised, unit-scaled coordinates" and `greedy_order` scales each coordinate to unit root mean square. New unit test: rescaling columns by factors between exp(-3) and exp(3) leaves the selection and the predictions unchanged. No discrepancy. The whole-representation ridge readouts are not scale-invariant (as signed: strength relative to mean coordinate variance); a limitation to state.
- Audit of the bootstrap: block 60, 2,000 resamples, seed 2026, whole cross-sections, same dates for both sides; ranks and nuisance regression recomputed in every resample; centred one-sided p-value. Consistent with Section 8 of the protocol.
- T3 oracle: the stored proxy equals an independent recomputation from raw returns and from the model's own input window in every run (maximum absolute error 4e-8, within-industry Spearman 1.0, no unmatched observation). The weak T3 readout is not a proxy error.
- Post-centred forecasts, validation MSE (raw, after subtracting the cross-sectional mean of the forecasts); the identity raw = centred + violation holds to machine precision:

| Run, seed | Twin raw | Twin centred | iTransformer raw | iTransformer centred | Raw gap | Centred gap | Share of raw gap removed by centring the twin |
|---|---|---|---|---|---|---|---|
| Main, 42 | 0.0863 | 0.0629 | 0.0468 | 0.0465 | 0.0395 | 0.0164 (95% interval 0.0086 to 0.0246) | 59% |
| Main, 123 | 0.0836 | 0.0651 | 0.0470 | 0.0467 | 0.0366 | 0.0184 | 50% |
| Main, 456 | 0.0863 | 0.0662 | 0.0476 | 0.0474 | 0.0387 | 0.0188 | 52% |
| Fold 1, 42 | 0.0712 | 0.0657 | 0.0436 | 0.0433 | 0.0277 | 0.0224 (0.0180 to 0.0274) | 20% |
| Fold 2, 42 | 0.0676 | 0.0551 | 0.0278 | 0.0275 | 0.0398 | 0.0276 (0.0225 to 0.0346) | 32% |
| Simulated A, 42 | 0.1184 | 0.1100 | 0.0968 | 0.0968 | 0.0216 | 0.0132 (0.0100 to 0.0165) | 39% |
| Simulated B, 42 | 0.0893 | 0.0884 | 0.0890 | 0.0889 | 0.0003 | -0.0005 | not meaningful (raw gap near zero) |

  Other models on the main split (raw, centred): masked full model 0.0920, 0.0915; linear own history (relative target) 0.0886, 0.0594; linear with market averages 0.0455, 0.0455; independent centred network (absolute target) 0.0553.
- Masking diagnostics at `block2.output`, main split, seed 42, validation (full, masked): forecast MSE 0.0468, 0.0920; reconstruction R-squared 0.922, 0.919; reconstruction error over the full condition's variance 0.078, 0.080; activation variance ratio 1.000, 0.996; squared shift between conditions 0.114 of the variance; median activation norm 11.417, 11.419; active latents 32, 32. Conditional C1: four features 0.201, 0.008; whole code 0.461, 0.194; full activation 0.631, 0.250. Conditional C2: 0.044, -0.028; 0.095, -0.003; 0.109, 0.013. Selected features (activation rate full, masked): 206 0.148, 0.131; 290 0.243, 0.052; 362 0.493, 0.597; 245 0.203, 0.179. Folds: reconstruction R-squared 0.913, 0.901 (fold 1) and 0.916, 0.912 (fold 2); C1 four features 0.070, -0.051 and 0.137, -0.039. Simulated A: reconstruction R-squared 0.952, 0.860; C1 0.439, -0.042.
- Seed variability of the full-minus-twin contrast, validation, main split (seeds 42, 123, 456): C1 at k = 4: 0.007, 0.091, 0.189 (mean 0.096, standard deviation 0.091); C1 whole code: 0.229, 0.242, 0.203 (mean 0.225, standard deviation 0.020); C2 at k = 4: 0.082, 0.083, 0.077; C2 whole code: 0.133, 0.144, 0.123.
- Readings (validation, exploratory):
  1. The earlier statement that centring recovers about 81% of the context gain compared networks trained on different targets and overstated the mechanical share. Centring the twin's own forecasts removes 50% to 59% of the gap on the main split and 20% to 32% on the folds; a gap of 0.016 to 0.028 remains with intervals excluding zero. It remains true that a centred own-history linear model trained on absolute volatility (0.0465) matches the iTransformer (0.0468).
  2. The collapse of C1 under masking is not explained by the autoencoder failing on masked activations on real data: reconstruction fidelity, norms, and sparsity are almost unchanged. What remains under masking (whole code 0.194, activation 0.250) is close to what the twin holds (0.232, 0.231). In simulated A the reconstruction does degrade under masking (0.952 to 0.860), so the attribution there is less clean.
  3. The seed instability of H2b for C1 lies in the four-feature readout, not in the representation: the whole-code contrast is stable across seeds (standard deviation 0.020) while the four-feature contrast is not (0.091).
- Tables: `outputs/study2_b3*/tables/proxy_oracle_audit.csv`, `postcentred_forecasts.csv`, `masked_attention_diagnostics.csv`, `masked_attention_features.csv`, `seed_variability.csv`. Logs: `logs/wulver/sweep-8.1769772.*`.
- **Pending:** researcher approval of the B4 draft in `preregistration/amendments.md`; then the `study2_b4` selection and its manifest; then, separately, authorisation of the single test evaluation.

## 2026-12-10 (night): amendment B4 approved; `study2_b4` selection

- Amendment B4 approved by the researcher 2026-12-10T22:27Z ("Ok", Discord), text at commit `192ee39`, approval recorded at `8e86755`.
- Job sweep-9 (1769790, Wulver, 17 min 23 s, exit 0, no traceback): `select` and `diagnostics` on `configs/study2_b4.yaml` (reuses `study2_b1` artefacts and the independent baseline of `study2_b3`). Train and validation only.
- Identity with B3: `readouts.pkl` (SHA-256 `909f7a5a...`) and `controls.npz` (`7f69833f...`) are byte-identical to those of `study2_b3`; all 1,990 train and validation scores agree exactly; diagnostics tables agree exactly; intervention plan and checkpoint hashes identical. The manifests differ only in `run_name` and the `secondary_analyses` block.
- Manifest: `outputs/study2_b4/selection/manifest.json`, SHA-256 `d3f2fd157cdfc9749d939d587e6b51edff1ee72abe03096ffae1e2b5ce900fa2`. Pre-unlock status: `docs/STATUS_2026-12-10_B4_PRE_UNLOCK.md`.
- **Pending gate:** researcher approval of this manifest and explicit authorisation of the single test evaluation.

## 2026-12-10 to 2026-12-11: single locked test evaluation (CONFIRMATORY)

- Authorisation: the researcher approved the manifest and the test run on 2026-12-10T22:48Z ("Ok for both manifest and test", Discord). Manifest gate recorded for `study2_b4` (SHA-256 `d3f2fd157cdfc9749d939d587e6b51edff1ee72abe03096ffae1e2b5ce900fa2`, commit `8cb4b8f`).
- Run: job sweep-10 (1769839, Wulver, a100_20g, 1 h 24 min 14 s, exit 0, no traceback), `configs/study2_b4.yaml`, stages `test` (with unlock) and `report`, code at commit `8cb4b8f`. Test period 2021-01-01 to 2025-12-31, 1,235 origins. The test split was read once; nothing was selected, fitted, or changed afterwards. Instrumentation checks: off-diagonal maxima 0.0.
- H1 (descriptive): relative MSE degradation 2.0%, drift 0.122, reconstruction R-squared 0.921. Met.
- Confirmatory family (seed 42; estimate, 95% interval, Holm p, decision):

| Test | Estimate | Interval | Holm p | Decision |
|---|---|---|---|---|
| H2a T1 | 0.363 | 0.292 to 0.409 | 0.004 | supported |
| H2a T2 | 0.616 | 0.580 to 0.645 | 0.004 | supported |
| H2a T3 | 0.022 | -0.006 to 0.049 | 0.066 | unsupported |
| H2b C1 | 0.093 | -0.014 to 0.172 | 0.027 | statistically detectable but practically weak (threshold 0.10) |
| H2b C2 | 0.076 | 0.014 to 0.121 | 0.009 | statistically detectable but practically weak (threshold 0.10) |
| H3a | 0.0050 | 0.0047 to 0.0052 | 0.004 | supported |
| H3b T1 | 0.694 | 0.653 to 0.726 | 0.004 | supported |
| H3b C1 | 0.033 | 0.029 to 0.037 | 0.004 | supported |

  Overall: H2a partially supported; H2b statistically detectable but practically weak; H3a and H3b supported. Block lengths 30 and 120 change only T3 (detectable but weak at 30).
- Secondary (descriptive, amendment B4), C1: S1 0.220 (0.168 to 0.236); S2 0.222 (0.107 to 0.285); S3 0.410 (0.297 to 0.461); S4 0.185 (0.156 to 0.209); S5 -0.057 (-0.103 to 0.004); S6 0.165 (0.077 to 0.222). C2: S1 0.045 (-0.005 to 0.090); S2 0.125 (0.043 to 0.190); S3 0.144 (0.053 to 0.231); S4 0.027 (0.012 to 0.052); S5 -0.018 (-0.035 to -0.004); S6 0.069 (0.015 to 0.115). Per seed H2b contrast for C1: 0.093, 0.168, 0.235. S7 (MSE change, targeted minus random): feature 362 +0.0032 (T1 examples), +0.0029 (C2 examples); features 216 and 206 about zero. S8: 0.0042 (0.0039 to 0.0043).
- Forecast MSE on test: iTransformer 0.0472, 0.0475, 0.0477; twin 0.0803, 0.0841, 0.0870; twin post-centred 0.0729, 0.0779, 0.0792; independent centred 0.0575, 0.0547, 0.0566; masked 0.1276; persistence 0.0642; linear with market averages 0.0453.
- Readings: (1) H2b is below the registered threshold for both concepts and is not reported as supported. (2) The functional evidence of H3a and H3b rests on feature 362; features 216 and 206 act about like random directions. (3) PCA is a better four-coordinate basis than the SAE for T1 (0.625 against 0.363) and C1 (0.249 against 0.191); the SAE is best for T2. (4) Attention-derived C1 information is stable across seeds at the whole-code level (0.222, 0.241, 0.228) and disappears under masking without loss of reconstruction fidelity; secondary evidence only.
- Full account: `docs/STATUS_2026-12-10_B4_FINAL.md`. Tables: `outputs/study2_b4/tables/`, `outputs/study2_b4/test_summary.json`, `outputs/study2_b4/summary.md`. Logs: `logs/wulver/sweep-10.1769839.*`.
- The test split is now spent: any further analysis on it is exploratory and must be labelled so.

## 2026-12-11: Study 3 pilot, variance decomposition of the local attention contrast (exploratory)

Not part of any protocol; no Study 3 protocol exists. Frozen Study 2 full forecasters, training and validation origins only; the test split was not read; no concept or target label was used.

- **Code:** `src/study3/attention_contrast.py`, `scripts/study3_contrast_variance.py`, `tests/test_study3_contrast.py` (4 passed), `scripts/wulver/study3_pilot.sbatch`. Uncommitted at run time (base commit 317049c locally, 8d0ddb4 on Wulver plus rsync).
- **Run:** Wulver job 1770891 (model-eval, 38 s, exit 0). Configs `configs/study2_b1.yaml` (seeds 42, 123, 456), `configs/study2_b1_fold1.yaml`, `configs/study2_b1_fold2.yaml` (seed 42). Checkpoint hashes in `outputs/study3_pilot/contrast_variance.meta.json`; table `outputs/study3_pilot/contrast_variance.csv`.
- **Definitions:** `a_full` is the attention output before residual and norm; `a_self` the same branch under the diagonal mask; `delta = a_full - a_self`; `peer` the projected sum over other tokens. "Date-common share" is the between-date part of the variance (the part shared by all 49 industries on a date). The regressions on the token's own block input are fitted on training origins and scored on validation origins.
- **Block 2, validation, seeds 42 / 123 / 456:**

| Quantity | Variance per token | Date-common share | Within-date R-squared from own block input |
|---|---|---|---|
| `a_full` | 8.41 / 7.80 / 7.77 | 0.980 / 0.965 / 0.937 | 0.368 / 0.308 / 0.224 |
| `a_self` | 16.88 / 16.00 / 15.60 | 0.557 / 0.549 / 0.550 | 1 by construction |
| `delta` | 9.02 / 9.09 / 9.50 | 0.037 / 0.055 / 0.083 | 0.988 / 0.978 / 0.956 |
| `peer` | 8.23 / 7.66 / 7.64 | 0.979 / 0.963 / 0.935 | 0.399 / 0.329 / 0.237 |

- Mean self-attention weight at block 2: 0.010, 0.010, 0.008 (uniform 0.0204); attention entropy 0.94, 0.91, 0.87 of its maximum. Blocks 1 and 3 and both folds show the same pattern (delta date-common share 0.002 to 0.195; within-date R-squared 0.905 to 0.997).
- **Reading:** in these forecasters attention is close to uniform pooling, so `a_full` is almost a single vector per date and `delta` is approximately the negated, cross-sectionally demeaned own value vector. The date-common (market-wide) content is cancelled in `delta`, not isolated by it, and 96% to 99% of its between-industry variation is a linear function of the token's own input. This applies to the Study 2 (relative volatility) forecasters only; a forecaster trained on the correlation target may attend differently. Variance shares are not information shares: the 2% to 6% of `a_full` that varies within date is not characterised here.

## 2026-12-11: Study 3 (Revision 3 plan), forecast gate (development, validation only)

Plan: `docs/DS733_Study3_Simplified_Revision3_Plan.md`. The researcher approved the gate criteria and the C2 definition (dependence heterogeneity) on Discord on 2026-12-11 before any forecaster was trained. Target: mean Pearson correlation with the 48 other industries over the next 20 trading days. Study 3 datasets end at the validation boundary; the 2021 to 2025 period is not loaded.

- **Code:** `src/study3/` (targets, concepts, data, baselines, attention_contrast, diagnostics, pipeline), `configs/study3/`, `tests/test_study3_*.py` (76 tests pass in total), `scripts/wulver/study3.sbatch`. `src/models/itransformer.py` gained optional branch sites (off by default; Study 2 paths unchanged). Uncommitted at run time (base commit 317049c).
- **Run:** Wulver job 1770971 (sweep-11, stages prepare and forecast, five configurations, about 4 minutes). Job 1770970 was cancelled before starting work (a unit test used a degenerate vector). Logs `logs/wulver/sweep-11.1770971.*`; tables `outputs/study3_*/tables/forecast_metrics.csv`; gate records `outputs/study3_*/gates.json`.
- **Data audit (main):** 6,977 training and 736 validation origins, no missing returns, no undefined target or proxy. Training target mean 0.488, standard deviation 0.214. Training within-industry rank correlations: C1 with T1 0.28, C2 with C1 -0.29, T3 with T1 0.43.
- **Validation MSE (correlation units):**

| Model | Main 2018 to 2020 (seeds 42 / 123 / 456) | Fold 1 2004 to 2006 | Fold 2 2011 to 2013 | Simulated positive | Simulated negative |
|---|---|---|---|---|---|
| Training mean per industry | 0.0424 | 0.0300 | 0.0573 | 0.0772 | 0.0010 |
| Persistence, 20 days | 0.0611 | 0.0294 | 0.0339 | 0.0436 | 0.0021 |
| Persistence, 60 days | 0.0537 | 0.0235 | 0.0263 | 0.0524 | 0.0014 |
| Exponentially weighted correlation | 0.0512 | 0.0191 | 0.0247 | 0.0405 | 0.0011 |
| Ridge, own history | 0.0491 | 0.0356 | 0.0628 | 0.0772 | 0.0010 |
| Ridge, context | 0.0435 | 0.0193 | 0.0227 | 0.0356 | 0.0010 |
| Self-only twin | 0.0456 / 0.0459 / 0.0458 | 0.0289 | 0.0525 | 0.0754 | 0.0010 |
| Full iTransformer | 0.0464 / 0.0439 / 0.0451 | 0.0234 | 0.0286 | 0.0282 | 0.0010 |

- **Gate, main run: FAILED.** Full beats both persistence references (mean 0.0451 against 0.0537 and 0.0611; seed 42 0.0464). Full does not beat the twin on every seed (relative gain -1.8%, +4.3%, +1.5%; mean 1.3%, required 5%). Seed 42 full minus twin: +0.0008 (95% block-bootstrap interval -0.0073 to 0.0066). The per-industry training mean (0.0424) and the context ridge (0.0435) are better than every neural model. Validation target variance 0.0489.
- **Secondary runs:** fold 1 passes (context gain 19%; full 0.0234 against 60-day persistence 0.0235, worse than the exponentially weighted estimate and the context ridge). Fold 2 fails the persistence conditions (0.0286 against 0.0263) with a context gain of 46%. Simulated positive control passes clearly (full 0.0282, context ridge 0.0356, twin 0.0754). Simulated negative control shows no context gain (0.00002), as it should.
- **Consequence:** per the plan, work on the main run stops at the gate. No activation was extracted and no dictionary was trained on any Study 3 run. Decision requested from the researcher.

## 2026-12-11: Study 3, decision D3: two alternative targets through the forecast gate (development, validation only)

Decision and rule recorded beforehand in `preregistration/study3_amendments.md` (D3); outcome in D4. Wulver job 1770991 (sweep-12, about 7 minutes), configs `configs/study3/{rel20,h60}{,_fold1,_fold2}.yaml`, base commit 317049c plus uncommitted Study 3 code. Tables `outputs/study3_{rel20,h60}*/tables/forecast_metrics.csv`.

| Validation MSE | Relative, 20 days: main (42 / 123 / 456) | fold 1 | fold 2 | 60-day horizon: main (42 / 123 / 456) | fold 1 | fold 2 |
|---|---|---|---|---|---|---|
| Training mean per industry | 0.0119 | 0.0099 | 0.0086 | 0.0285 | 0.0192 | 0.0501 |
| Persistence, 20 days | 0.0155 | 0.0147 | 0.0123 | 0.0614 | 0.0235 | 0.0271 |
| Persistence, 60 days | 0.0110 | 0.0102 | 0.0088 | 0.0560 | 0.0169 | 0.0180 |
| Exponentially weighted correlation | 0.0096 | 0.0089 | 0.0074 | 0.0398 | 0.0107 | 0.0163 |
| Ridge, context | 0.0094 | 0.0087 | 0.0074 | 0.0334 | 0.0112 | 0.0127 |
| Self-only twin | 0.0188 / 0.0188 / 0.0187 | 0.0151 | 0.0141 | 0.0332 / 0.0337 / 0.0337 | 0.0194 | 0.0432 |
| Full iTransformer | 0.0114 / 0.0115 / 0.0114 | 0.0107 | 0.0088 | 0.0402 / 0.0395 / 0.0405 | 0.0133 | 0.0181 |
| Target variance on validation | 0.0187 | 0.0156 | 0.0141 | 0.0353 | 0.0147 | 0.0199 |

- **Relative, 20 days, main: gate FAILED** on the persistence conditions only. Context gain 39.5%, 39.1%, 39.1% (the twin is at the level of the target variance, so own history carries no information about this target). Full minus 60-day persistence on seed 42: +0.0004 (-0.0002 to 0.0010). The exponentially weighted estimate and the context ridge are about 17% better than the full model. The twin centred afterwards scores 0.0185 to 0.0187, so centring arithmetic does not explain the context gain.
- **60-day horizon, main: gate FAILED**; the full model is 17% to 21% worse than its twin.
- Folds: relative target fails on fold 1 (persistence) and passes on fold 2; 60-day horizon passes on fold 1 and fails on fold 2 (persistence).
- No activation extracted, no dictionary trained. Stopped per the rule of D3.

## 2026-12-11: Study 3, error decomposition of the relative-target forecasts (diagnostic from saved predictions, validation)

Computed on the Wulver login node from the saved validation predictions of job 1770991 (no training, no activations). Validation MSE split into the squared mean error per industry (between) and the remainder (within), seeds 42 / 123 / 456: full 0.0007 / 0.0007 / 0.0010 between and 0.0107 / 0.0108 / 0.0104 within; twin 0.0088 / 0.0089 / 0.0089 and 0.0100 / 0.0099 / 0.0098; 60-day persistence 0.0001 and 0.0109; exponentially weighted 0.0003 and 0.0093; per-industry training mean 0.0022 and 0.0097. Target variance 0.0187, within-industry 0.0097. Mean within-industry rank correlation with the target: full 0.168 / 0.166 / 0.159, twin about 0, persistence 0.154. Share of variance that is a per-industry constant: target 0.45 (train) and 0.48 (validation); relative C1 0.62 and 0.68; C2 0.11 (train). Reading: the 39% context gain is entirely between industries; over time within an industry the full model is not better than its twin in squared error. Details in `reviews/study3_r4_plan_review_2026-12-11.md`.

## 2026-12-11: Study 3, Revision 4 (decision D5): exploratory interpretation of the relative-target forecasters

Exploratory; the forecast gate of these forecasters failed and was overridden for this purpose only (`preregistration/study3_overrides.json`). Validation origins only; no test data loaded. Commit 07d593c. Wulver job 1771004 (sweep-13), configs `configs/study3/r4_{main,synth_pos,fold1,fold2,synth_neg}.yaml`, frozen forecasters of job 1770991 (and 1770971 for the simulated controls). Full account: `docs/STATUS_STUDY3_R4_EXPLORATORY.md`. Tables: `outputs/study3_r4_*/tables/`.

Headline numbers, main split, seeds 42 / 123 / 456, k = 4 unless stated:
- Audit, block 2: attention output 97.8% / 98.0% / 98.4% date-common; attention output and peer message differ by 0.4% in squared norm; self-attention weight 0.029; uniform peer weights at all blocks change MSE by +5.2% / +8.4% / +10.7%.
- Fidelity (SAE, K = 32): MSE degradation 3.4% to 5.4% at the residual sites, about 0% at the attention sites; drift 0.24 to 0.26 (block 1 output), 0.26 to 0.28 (block 2 output, above the 0.25 reference), 0.04 (attention sites).
- T1, T2, T3 at block 1 output: SAE 0.32 / 0.27 / 0.34, 0.52 / 0.60 / 0.48, 0.35 / 0.43 / 0.35; PCA 0.46 / 0.37 / 0.44, 0.56 / 0.61 / 0.48, 0.28 / 0.34 / 0.22.
- C1 (relative) at block 2 output: within-industry SAE 0.17 / 0.23 / 0.19, PCA 0.22 / 0.23 / 0.19, full activation 0.51 / 0.53 / 0.51 (mean 0.52); per-date cross-sectional SAE 0.39 / 0.50 / 0.44, PCA 0.55 / 0.59 / 0.48; twin about 0. At the attention output and peer message: at most 0.04 within-industry.
- C2: at most 0.10 with four coordinates at any source.
- C1 SAE subset ablation at block 2 output: forecast change 3.2 / 4.9 / 3.5 times matched random directions; excess focal error +9.5% / +16.1% / +8.6% of the clean error (intervals exclude zero); PCA +4.8% / +12.5% / +10.1%.
- Peer shift (focal history fixed): rank correlation of forecast change with the change of relative C1 0.86 / 0.86 / 0.85; twin unchanged.
- Folds (seed 42): same pattern, weaker; ablation error increase 1.4% and 1.6% with intervals including zero.
- Simulated positive control: planted state read by four SAE features at 0.71 (block 2 output) and 0.76 (attention output), PCA 0.36 and 0.58, twin -0.04. Negative control: all relational readouts between -0.05 and 0.03.
- Seed 42 intervals (block 60): C1 SAE minus PCA within-industry -0.05 (-0.07 to -0.02); full minus twin +0.17 (0.11 to 0.19); peer-message SAE minus attention-output SAE -0.01 (-0.03 to 0.02).

The bootstrap for the folds and simulated controls was still running when this entry was written.

Update, same day: job 1771004 completed (5 h 10 min, exit 0, no errors). Fold and control intervals (seed 42, k = 4, block 60):
- C1 full minus twin at block 2 output: fold 1 +0.08 (0.06 to 0.11) within-industry, +0.22 (0.17 to 0.29) cross-sectional; fold 2 +0.09 (0.05 to 0.11), +0.32 (0.27 to 0.39).
- C1 SAE minus PCA: fold 1 -0.06 (-0.07 to -0.03), -0.09 (-0.14 to -0.04); fold 2 0.00 (0.00 to 0.03), -0.10 (-0.14 to -0.07).
- C2: negative, with one exception, fold 1 PCA cross-sectional 0.23 (0.13 to 0.31), not repeated in fold 2 or the main split.
- Positive control, planted state: SAE minus PCA +0.36 (0.28 to 0.39); full minus twin +0.76 (0.59 to 0.81). Negative control: residual-stream estimates within 0.02 of zero; a few attention-branch differences up to 0.06 exclude zero (noise floor of about 0.05).
Details in docs/STATUS_STUDY3_R4_EXPLORATORY.md, Section 8.1.

## 2026-12-20: descriptive export of feature 362 and the volatility level over validation and test dates (post hoc, exploratory)

- Authorisation: the researcher asked for the figure on validation and test data (Discord, 2026-12-20T22:17Z). Wulver job 1799942 (model-eval-3, general partition, 36 s, exit 0): `scripts/exploratory/feature_timeseries.py --config configs/study2_b4.yaml --unlock-test`. Log `logs/wulver/model-eval-3.1799942.out`. Table `outputs/study2_b4/tables/feature_timeseries_T1_362.csv`.
- Reads cached activations of the full model (seed 42, `block2.output`) on the validation and test splits and encodes them with the frozen SAE. Nothing is fitted or selected; no registered output is changed. This is a second read of test-period activations after the single registered evaluation and is labelled as such in the report.
- Feature 362: active share 0.493 (validation), 0.449 (test). Mean within-industry Spearman correlation with T1: 0.614 (validation), 0.459 (test); range over industries on test 0.08 to 0.80.
- Figure `drafts/figures/feature_timeseries.pdf` shows the industry with the median validation correlation (Insur; validation 0.619, test 0.276).
