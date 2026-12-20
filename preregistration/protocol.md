# Pre-registration protocol: Sparse Autoencoders for Interpreting Inverted Time-Series Transformers

**Status: DRAFT, NOT REGISTERED.** This file becomes the registered protocol only when the researcher reviews it and explicitly authorises `python -m src.pipeline --config configs/main.yaml --stage approve --gate protocol --approved-by NAME`. That command records the SHA-256 of this file, the SHA-256 of `configs/main.yaml`, `configs/industry_groups.yaml`, and the raw data file, the UTC time, and the Git commit in `preregistration/approvals.json` and `preregistration/protocol.sha256`. It refuses to run while `src/`, `configs/`, or this file have uncommitted changes. A local hash and timestamp is a practical record, not independent third-party registration. After approval, an edit to this file or to a bound file closes the selection gate; later changes go to `preregistration/amendments.md` and never replace this text.

- Course: DS733 Deep Unsupervised Learning, New Jersey Institute of Technology (NJIT), Fall 2026
- Researcher: Ananta Dian Pradipta
- Draft history: first draft 2026-12-01; revised 2026-12-02 following `docs/DS733_Agent_Concept_and_RQ_Update.md` (see `docs/CHANGELOG_2026-12-02.md`). Both revisions precede any approval.
- Sources: `docs/DS733_Project_Context.md`, `docs/DS733_SAE_iTransformer_Implementation_Instructions.md`, `docs/DS733_Agent_Concept_and_RQ_Update.md` (the last takes precedence where they differ)
- Machine-readable settings: `configs/main.yaml`, `configs/industry_groups.yaml`

Abbreviations: SAE, sparse autoencoder; RQ, research question; RMS, root mean square; RMSE, root mean squared error; MAE, mean absolute error; MLP, multilayer perceptron; PCA, principal component analysis; EWMA, exponentially weighted moving average; HAR, heterogeneous autoregressive; OOS, out of sample; CI, confidence interval.

## 1. Disclosure of what has been inspected before registration

1. The raw data file was downloaded and audited on 2026-12-01: date range, split sizes, missing-value counts, and a training-split autocorrelation diagnostic of absolute and squared returns (Section 4.4).
2. Concept proxies were computed on the real data twice, once under the first-draft registry (T2 = volatility acceleration) on 2026-12-01 and once under the current registry (T2 = directional momentum) on 2026-12-02. In both cases the only quantity looked at was the count of defined and undefined proxy values per split. No proxy distribution, no forecast, no activation, no SAE feature, and no concept association on real data has been computed or viewed. The first-draft proxy cache was overwritten.
3. The replacement of T2 was decided by the researcher on 2026-12-02 to diversify the temporal concepts (direction in addition to magnitude). It was not prompted by any result on real data, because none exists.
4. The full pipeline was run on synthetic data (`configs/smoke.yaml`) under both registries to test the code. Those outputs are not evidence.
5. No model has been trained on the real data as of this draft.

If anything further is inspected before approval, it is added here before the hash is taken.

## 2. Research questions and hypotheses

Exactly three research questions. The narrative is Discover, Interpret, Validate. Forecasting quality is a prerequisite, not a research question.

| ID | Research question | Goal | Hypotheses |
|---|---|---|---|
| RQ1: Sparse Feature Discovery | Can SAE decompose iTransformer's dense representations into sparse, information-preserving features? | Discover sparse feature directions. | H1 |
| RQ2: Semantic Interpretability | What temporal patterns and cross-variable relationships has iTransformer learned from historical time series? | Identify temporal and cross-variable concepts. | H2a, H2b, H2c |
| RQ3: Functional Validation | Are the discovered features merely correlated with financial concepts, or does iTransformer actually use them when forecasting? | Validate whether the discovered features actually influence forecasts. | H3a, H3b |

Successful reconstruction (RQ1) is not evidence of semantic interpretability (RQ2), and semantic association is not evidence of functional influence (RQ3). RQ3 is not a procedure for improving forecasts and does not establish economic causality.

| Hypothesis | RQ | Scope | Confirmatory tests |
|---|---|---|---:|
| H1 | RQ1 | Sparse reconstruction and preservation of forecasting information | 0 (descriptive) |
| H2a | RQ2 | Temporal concept association: T1, T2, T3 | 3 |
| H2b | RQ2 | Contextual concept association: C1, C2 | 2 |
| H2c | RQ2 | Cross-variable association after versus before the first attention operation | 2 |
| H3a | RQ3 | Targeted ablation versus matched-magnitude random directions, five concepts weighted equally | 1 |
| H3b | RQ3 | Directional steering of the T1 feature | 1 |
| Total | | | 9 |

## 3. Data, splits, and target (fixed)

- Source: Kenneth R. French Data Library, 49 Industry Portfolios, daily, value-weighted block. File `49_Industry_Portfolios_daily_CSV.zip`, SHA-256 `b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520`, retrieved 2026-12-01, vintage "created using the 202609 CRSP database". The series is revised historically; this is a retrospective benchmark, not a point-in-time backtest.
- Period 1990-01-02 to 2025-12-31, 9,067 trading days, 49 industries, zero missing returns in the period. Returns are converted from percent to decimal once; sentinels -99.99 and -999 are mapped to missing before conversion. Missing returns are never filled; a window with any missing input or target is dropped, and the study pauses if more than 5% of a split's windows are lost.
- Splits by calendar date: train 1990-01-01 to 2017-12-31; validation 2018-01-01 to 2020-12-31; test 2021-01-01 to 2025-12-31. An origin belongs to a split only if the origin and all five target days lie in that split. Validation and test inputs may reach back into earlier splits. Resulting origins: train 6,992 (1990-03-27 to 2017-12-21); validation 751 (2018-01-02 to 2020-12-23); test 1,250 (2021-01-04 to 2025-12-23).
- Input at origin t: `X[t] = r[t-59:t+1, :]` (60 days by 49 industries), standardised with per-industry mean and standard deviation from training dates only (epsilon 1e-8). No per-window normalisation.
- Target: `Y[t,i] = sqrt(mean(r[t+1:t+6,i]**2))`, the RMS of the next five daily decimal returns. Not annualised. Models are optimised on `100 * Y` (percentage points) with mean squared error; all reported metrics are in decimal units.

## 4. Forecasting prerequisite

### 4.1 Models

- iTransformer adaptation (after Liu et al., 2024): shared `Linear(60,128)` temporal embedding, no variate identity or positional embedding, 3 post-norm blocks, 4 heads, feed-forward 128 to 256 to 128 with GELU, dropout 0.1, final LayerNorm, shared `Linear(128,1)` plus softplus plus 1e-6. AdamW, learning rate 1e-3, weight decay 1e-4, batch 64, up to 100 epochs, early stopping patience 10 on validation RMSE, gradient clipping at 1.0. Seeds 42 (primary), 123, 456. Divergences from the reference implementation are listed in `src/models/itransformer.py`; this is not a reproduction of published benchmark scores.
- Channel-independent MLP: the same network without attention (and without the post-attention normalisation), same training settings.
- Classical baselines on the same origins: five-day persistence (trailing 5-day RMS; the primary reference), 20-day historical volatility, EWMA (lambda 0.94 or 0.97 chosen on validation; state initialised from the first 20 training observations), HAR-style per-industry least squares of next-five-day mean squared return on trailing 1, 5, and 22-day mean squared returns (variance clipped at 1e-12).

### 4.2 Metrics

Pooled and per-industry RMSE and MAE; OOS R-squared relative to persistence, `1 - sum((y-yhat)^2)/sum((y-y_persistence)^2)`. Forecast differences on test use the paired moving-block bootstrap of Section 8.

### 4.3 Readiness gate (validation only)

The gate passes if the primary-seed iTransformer has validation RMSE below persistence. If it fails, one tuning grid is allowed for both neural models: learning rate {3e-4, 1e-3}, dropout {0, 0.1}, weight decay {1e-4, 1e-3}. Settings are evaluated in a fixed order (the default setting first, then the grid in the order listed in the configuration); the lowest validation RMSE wins and an exact tie goes to the earliest setting in that order. The chosen setting is used for all seeds. If the gate still fails the study pauses for a researcher decision. Performance relative to EWMA, HAR, and the MLP is reported; if the iTransformer does not beat the MLP, no claim that attention improves prediction is made. The researcher approves the readiness record before activations are extracted. Test performance is reported as obtained, even if weak.

### 4.4 Persistence diagnostic

On the training split, the mean across industries of the autocorrelation of absolute returns is 0.25 (lag 1), 0.27 (lag 5), 0.21 (lag 20); for squared returns 0.20, 0.24, 0.16. The data therefore exhibit volatility persistence. T1 below measures the historical volatility magnitude, not persistence itself.

## 5. Representations and sparse autoencoders (RQ1)

- Frozen forecaster in eval mode. Sites: `embedding`, `block1.post_attention` (normalised residual after attention, before the feed-forward network), `block1.output`, `block2.output`, `block3.output`. Activations `[T,49,128]` are flattened to token rows only for SAE training.
- Top-K SAE per site, shared across industries: `z = TopK_k(ReLU(W_e(h - b_d) + b_e))`, `h_hat = W_d z + b_d`, mean squared error loss, unit-norm decoder columns enforced after every step, decoder bias initialised to the training activation mean, encoder initialised to the decoder transpose. Dictionary 512; primary K = 8; sensitivity K = 4, 16, 32. AdamW, learning rate 1e-3, no weight decay, batch 2048, up to 50 epochs, patience 5 on validation reconstruction. Simplified relative to Gao et al. (2025): no auxiliary loss, no dead-feature resampling.
- Primary seed: all five sites at all four K. Seeds 123 and 456: all five sites at K = 8. The SAE seed equals the forecaster seed.
- Representation baselines fitted on the same training rows: raw neurons (128 coordinates); PCA with q in {4, 8, 16, 32, 64, 128}; dense autoencoder (same architecture, 512 units, ReLU only).
- Metrics: reconstruction mean squared error; reconstruction R-squared relative to the site's training mean (same denominator for all methods); realised mean L0; dead-feature ratio per split; forecast RMSE when the whole activation tensor at one site is replaced by its reconstruction, and the relative RMSE degradation against the clean forecast.

**H1 (descriptive, no p-value).** At K = 8, at one contextual site, test reconstruction R-squared is at least 0.80 and relative test RMSE degradation is at most 10%. The site is fixed on validation: the contextual site (`block1.post_attention`, `block1.output`, `block2.output`, `block3.output`) that meets both thresholds on validation with the highest validation R-squared; if none qualifies, `block3.output`. All sites are reported.

## 6. Concepts and semantic validation (RQ2)

### 6.1 Five primary concepts (proxies from raw decimal returns through origin t)

Let `R_w(t,i) = sqrt(mean(r[t-w+1:t+1,i]^2))`.

| ID | Concept | Information dimension | Proxy |
|---|---|---|---|
| T1 | Elevated historical volatility (volatility clustering proxy) | Magnitude | `R_20(t,i)`, the trailing 20-day RMS return |
| T2 | Directional momentum | Direction | `prod(1 + r[u,i], u = t-19..t) - 1`, the signed trailing 20-day compounded return |
| T3 | Recent extreme shocks | Unusual events | `max(abs(r[t-4:t+1,i]))` |
| C1 | Market-wide co-movement | Global dependency | Mean signed Pearson correlation of industry i with the 48 others over the trailing 60 days |
| C2 | Industry-group co-movement | Local dependency | Mean trailing 60-day within-group correlation minus mean outside-group correlation |

T2 uses raw decimal simple returns, is signed, is origin-inclusive, and requires all 20 observations; missing returns are never filled. It measures cumulative directional performance, not monotonicity or persistence of a trend. Directional momentum is less directly tied to a non-directional volatility target than T1 or T3; it is a deliberate test of whether the model retains directional information, and a weak or absent association is a valid outcome. The proxy will not be tuned, replaced by absolute momentum, or re-signed on test.

The concepts are not assumed to be statistically independent; T1 and T3 in particular are expected to be correlated.

Groups for C2 (researcher-proposed, not official sector definitions): technology {Hardw, Softw, Chips}; healthcare {Hlth, MedEq, Drugs}; finance {Banks, Insur, Fin, RlEst}; energy {Oil, Coal}; construction {BldMt, Cnstr}. C2 is defined only for these 14 industries; "outside" means every industry not in the token's group. Self-correlation is excluded. A proxy is missing, never zero, when any correlation it needs is undefined. On the real data all five proxies are defined for every eligible token row in every split.

Proxies are never used to train a forecaster or an SAE.

### 6.2 Candidate selection (validation only)

For each concept, site, method (SAE, raw, PCA, dense autoencoder), and seed:

1. Eligibility. A coordinate must be finite and nonconstant on the eligible validation rows. Top-K SAE features must also be active in at least 1% and at most 95% of those rows. Each industry needs at least 50 valid observations and nonzero variance in feature and proxy; at least half of the concept's industries must give a valid correlation.
2. Score. Spearman correlation between the coordinate and the proxy within each industry over validation dates, then the unweighted mean of the signed correlations over the concept's fixed industry set (49, or 14 for C2). Invalid correlations contribute zero. Absolute correlations are never averaged.
3. Choice. One candidate per concept, site, method, and seed: maximum absolute score, ties to the lower index. Orientation `s = sign(validation score)` is frozen. The test score is `s` times the same statistic on test. Signs are never flipped on test. A negative orientation is legitimate (for T2, a nonnegative feature may track downward as well as upward cumulative returns); the orientation and the held-out oriented association are both reported.
4. If nothing qualifies, the evidence is recorded as missing. The same feature may be selected for several concepts; overlaps are reported.
5. The selection manifest records hashes, indices, signs, scores, coverage, activation rates, candidate counts, controls, and thresholds. The researcher approves it before the test stage.

Primary sites: `embedding` for temporal hypotheses; `block1.output` for contextual and intervention hypotheses; `embedding` and `block1.post_attention` for the contextualisation comparison. Feature indices are not comparable across layers or seeds.

### 6.3 Confirmatory hypotheses for RQ2 (primary seed 42, Top-K SAE, K = 8)

- **H2a** (three tests): T1, T2, T3 at `embedding`. Held-out oriented mean correlation at least 0.20 (practical threshold) and Holm-adjusted p below 0.05. The significance test is against zero, not against 0.20.
- **H2b** (two tests): C1, C2 at `block1.output`. Same rule.
- **H2c** (two tests): for C1 and C2, oriented correlation at `block1.post_attention` minus oriented correlation at `embedding` is positive with Holm-adjusted p below 0.05. Each dictionary's candidate is selected independently on validation. A layer difference does not establish a mechanism that is specific to attention.

### 6.4 Mandatory secondary outputs for RQ2 (not in the confirmatory family)

1. SAE versus raw neurons, PCA (all 128 components as candidates), and the dense autoencoder, each selected by the same validation rule: paired difference of held-out oriented correlations with paired block-bootstrap CIs, at every site, primary seed. Candidate counts and eligible counts are reported for both sides, because a larger dictionary offers more chances of a high validation score. No claim of SAE superiority is made from H2a alone. Candidate-budget matching is not performed.
2. iTransformer versus the attention-free MLP for every concept (C1 and C2 are the ones of interest) at `embedding` and `block1.output`, with separate SAEs, as paired differences with paired block-bootstrap CIs.
3. Cross-concept selectivity matrix: each selected SAE feature against all five proxies.
4. Conditional association: within-industry partial Spearman correlation of each selected SAE feature with its proxy after controlling for the temporal proxies other than its own (for C1 and C2: T1, T2, T3). Descriptive.
5. Candidate coverage, activation rates, and per-seed results.

## 7. Interventions (RQ3)

- Operation at `block1.output` on one source token: `h_prime[t,i] = h[t,i] + alpha * z[t,i,j] * d_j`, with `d_j` the unit-norm decoder column of the site's own SAE. The original activation is the base, so the reconstruction residual is preserved. No re-encoding. Alpha in {-1, -0.5, 0.5, 1}; alpha 0 is the clean forward. Intervention candidates are the validation-selected `block1.output` features; nothing is reselected on test.
- Examples: token-window rows where the selected feature is active (`z > 0`) and the concept proxy is defined (for C2, group members only). If more than 2,000 exist per concept and seed, a uniform sample without replacement with seed 2026. Sampling never uses forecasts or effects. The same examples serve every alpha and control. Activation coverage (active rows over eligible rows) and sampling coverage (sampled over active) are reported.
- Controls: (a) 20 fixed random unit directions per concept, site, and seed (seed 2026), applied with the same scalar `alpha * z` (primary control); (b) up to 10 matched SAE features nearest in standardised log activation frequency and log mean positive magnitude on validation, excluding all selected concept features, applied with the selected feature's magnitude and compared on examples where the control feature is also active; (c) the attention-free MLP with its own SAE at `block1.output`; (d) a single-token change at `block3.output`, which must leave all other forecasts unchanged within 1e-6 in decimal units. If (c) or (d) fails, the analysis stops until the instrumentation is fixed.
- Measures for source i: `self = |Delta[i->i]|`, `other = mean over q != i of |Delta[i->q]|`, `all = mean over q of |Delta[i->q]|`, in decimal volatility units. Reported per alpha and control: signed and absolute effects, self effect relative to the clean forecast, and the change in squared forecast error.
- For every intervened feature the held-out oriented association with its proxy (with CI) is reported next to its intervention effect.

**H3a** (one test). For each concept c, the conditional contrast `D_c` is the mean over that concept's examples of (targeted `all` effect at alpha = -1 minus the mean `all` effect of the 20 random directions on the same example). The statistic is `(1/5) * sum_c D_c`, where a concept with no candidate or no example contributes zero. Inside each bootstrap resample `D_c` is recomputed as a ratio (sum over resampled dates divided by the number of resampled examples); if a resample contains no example of an otherwise available concept, that concept contributes zero in that resample. H3a holds if the statistic is positive with Holm-adjusted p below 0.05. Secondary: the date-level version (per-date means, zero where a concept is inactive on a date) and the share of empty-denominator resamples.

**H3b** (one test). For the T1 feature selected at `block1.output` with frozen sign `s`: the mean over examples of `s * (yhat_self(alpha=+1) - yhat_self(alpha=-1))` is positive with Holm-adjusted p below 0.05. All alpha levels, the share of examples moving in the expected direction, and the random-direction response are reported descriptively. No directional steering hypothesis is stated for T2, T3, C1, or C2.

Secondary: source-by-target effect matrices; for C2, same-group minus outside-group absolute effect against the random-direction control; for C1, propagation breadth (share of other forecasts whose absolute change exceeds the 95th percentile of validation random-direction effects, threshold frozen in the manifest).

## 8. Statistical analysis

- Paired moving-block bootstrap over ordered forecast origins: block length 60 trading days, 2,000 resamples, seed 2026, uniformly drawn block starts, blocks concatenated and truncated to the sample length. Whole cross-sections are resampled; industries are never resampled independently. Per-industry correlations are recomputed on every resample.
- Percentile 95% CI, marginal, not simultaneous. One-sided p-value for a positive effect against zero: `p = (1 + count((theta_boot - theta_obs) >= theta_obs)) / (B + 1)`. The fraction of invalid resamples is reported for every test.
- Confirmatory family: exactly nine p-values (H2a 3, H2b 2, H2c 2, H3a 1, H3b 1), Holm-corrected together. A test that cannot be evaluated enters with p = 1.
- Decision rule for each test (exhaustive, applied in this order; the practical threshold is 0.20 for H2a and H2b and zero for the others):
  1. *not evaluable*: the estimate is missing.
  2. *supported*: estimate above zero, Holm p below 0.05, estimate at or above the threshold.
  3. *statistically detectable but practically weak*: estimate above zero, Holm p below 0.05, estimate below the threshold.
  4. *inconclusive*: estimate above zero, Holm p at or above 0.05, and either raw p below 0.05 or (threshold above zero and estimate at or above it).
  5. *unsupported*: all other cases.
- Compound hypotheses (H2a, H2b, H2c): the common label if all subtests agree; *partially supported* if at least one but not all subtests are supported; *unsupported* if every subtest is unsupported or not evaluable; *inconclusive* otherwise.
- Primary inference uses seed 42. Seeds 123 and 456 are replications with their own selected indices and signs; they are summarised descriptively and not pooled as independent observations.
- Bootstrap intervals are computed for every SAE candidate on all seeds and for baseline-method candidates on the primary seed.
- Sensitivity: the nine tests are repeated with block lengths 30 and 120 (Holm within each), reported as secondary.

## 9. Exploratory only

`E_VOL_ACCEL`, volatility acceleration, `R_5 / (R_20 + 1e-8)` (primary T2 in the first draft; now exploratory and excluded from the primary registry, candidate selection, the confirmatory family, and the H3a aggregate); T5 negative lag-one return autocorrelation over 60 days; C3 absolute last-day residual from a trailing 60-day market regression; C4 lagged cross-correlations at lags 1, 2, 5. Any other feature, event, proxy length, or grouping examined after the locked tests is exploratory and labelled as such. The former exploratory entry T4 (20-day compounded return) no longer exists; it is now primary T2.

## 10. Order of operations and locks

1. Protocol approval (this file, with the configuration, raw data, and commit bound to it) before any feature association is computed.
2. Forecast readiness record approved before activation extraction.
3. Models and SAEs fitted on train; candidates, signs, controls, and thresholds chosen on validation.
4. Selection manifest approved; its hash and the checkpoint hashes are checked at test time.
5. One locked evaluation on test with `--unlock-test`. No retuning from test results.

Every stage marker records the Git commit that produced it. A code change after approval is logged in `amendments.md` with its reason.

## 11. Decisions taken, operational choices, and limitations

Decided by the researcher: the nine-test family is kept and the comparison with alternative representations is mandatory but secondary (Option A); T2 is directional momentum; RQ3 is named Functional Validation.

Operational choices made where the specifications left room (change any of these before approval if you disagree):

1. The 1% to 95% activation-rate rule applies to Top-K SAE features only, not to dense autoencoder units.
2. PCA candidates for association are all 128 components.
3. The inconclusive and unsupported rules in Section 8, and the compound-hypothesis rule.
4. The empty-denominator rule for H3a (zero contribution in that resample) and the ratio form of H3b.
5. Intervention examples require the concept proxy to be defined (C2: group members only).
6. "Best qualifying site" for H1 means highest validation R-squared.
7. The SAE seed equals the forecaster seed.
8. Conditional association uses rank residualisation on the evaluation split itself (a descriptive partial correlation), with the temporal proxies other than the concept's own as controls.
9. The MLP comparison uses the sites `embedding` and `block1.output`, primary seed only.

Limitations to keep in view:

1. T1 and T3 are deterministic functions of the input window and of one another's ingredients. A correlation of 0.20 at the embedding is a low bar that raw neurons may also clear; H2a alone says nothing about what sparsity adds. Section 6.4 item 1 is the relevant evidence.
2. T2 and the leverage effect. In equity data, negative cumulative returns coincide with high volatility. A feature selected for T2 with negative orientation may be a volatility feature rather than a directional one. The conditional association controlling for T1 and T3 (Section 6.4 item 4) and the selectivity matrix are the checks; a T2 result should not be read as directional information unless it survives them.
3. T2 and nonnegative features. The embedding is a linear map of the input, so signed momentum is linearly available there by construction unless the learned weights discard it. An SAE feature is nonnegative and can track only one side of a signed proxy, which attenuates its rank correlation. A weak T2 association at the embedding therefore does not show that directional information is absent from the dense representation; the raw-neuron and PCA comparisons address that.
4. T2 in H3a. If the model does not use directional information, the T2 contrast will be near zero and will pull the equal-weight H3a aggregate towards zero. This is intended and conservative; the per-concept contrasts are reported.
5. T1 is also the strongest simple predictor of the target, so a positive H3b response shows functional influence of that direction, not that the feature is the unique carrier of the concept.
6. C1 tends to rise in the same periods as volatility; H2b by itself does not separate the two.
7. Five-day targets overlap and volatility is persistent. With blocks of 60 days there are about 12 blocks in validation and 21 in test, so bootstrap intervals are coarse.
8. Validation (2018 to 2020) contains the March 2020 episode; candidates selected there may reflect crisis dynamics.
9. Random unit directions are not on the activation manifold; matched SAE features are the complementary control.
10. An intervention effect is evidence about the network, not about economic causality.
11. The approval record identifies the implementation by Git commit and requires a clean working tree at approval time, but it cannot prevent later commits; those are disclosed through stage markers and the amendment log.

## 12. References

- Liu et al. (2024). "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting." International Conference on Learning Representations (ICLR).
- Gao et al. (2025). "Scaling and Evaluating Sparse Autoencoders." ICLR.
- Oublal et al. (2026). "TimeSAE: Causal Sparse Decoding for Faithful Explanations of Black-Box Time Series Models." International Conference on Machine Learning (ICML). Bibliographic details not yet verified.
- Kenneth R. French Data Library, 49 Industry Portfolios.
