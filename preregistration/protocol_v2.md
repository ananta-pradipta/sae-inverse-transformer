# Pre-registration protocol, version 2: Sparse Autoencoders for Interpreting Inverted Time-Series Transformers

**Status: DRAFT FOR RESEARCHER REVIEW, NOT REGISTERED.** This file becomes the registered protocol of the redesigned study only when the researcher reviews it and explicitly authorises `python -m src.study2.pipeline --config configs/study2.yaml --stage approve --gate protocol --approved-by NAME`. Approval records the SHA-256 of this file, of the bound configuration files, and of the raw data file, with the UTC time and Git commit, and requires a clean, committed working tree. No model for this study is trained before that approval. The first protocol (`protocol.md`, registered 2026-12-02) is not edited; its study ("the pilot") was closed at the validation stage by amendment A3 (2026-12-10) and its test split was never read.

- Course: DS733 Deep Unsupervised Learning, New Jersey Institute of Technology (NJIT), Fall 2026
- Researcher: Ananta Dian Pradipta
- Draft history: first draft 2026-12-10; revised the same day after the full reading of the closest prior work (two controls added), after the researcher's question on folds (fold replications made mandatory), and to match the implementation (items marked in Sections 5 to 7). All revisions precede any approval and any training.
- Machine-readable settings: `configs/study2.yaml` (main split), `configs/study2_fold1.yaml`, `configs/study2_fold2.yaml`, `configs/study2_synth_a.yaml`, `configs/study2_synth_b.yaml`; code in `src/study2/`.
- Relation to the pilot: same research questions, dataset, forecaster architecture, and sparse autoencoder family. Changed: forecasting objective, horizon, concept proxies, measurement of concept recovery, controls, and the confirmatory family. Every change was prompted by validation-stage or training-period information from the pilot, disclosed in Section 1.

Abbreviations: SAE, sparse autoencoder; RQ, research question; RMS, root mean square; MSE, mean squared error; RMSE, root mean squared error; MLP, multilayer perceptron; PCA, principal component analysis; HAR, heterogeneous autoregressive; CI, confidence interval; LOO, leave one out.

## 1. Disclosure of what has been inspected before registration

1. Everything in the pilot through phase P3, on the training (1990 to 2017) and validation (2018 to 2020) splits: forecaster and baseline accuracy for the five-day volatility-level target; SAE, PCA, and dense autoencoder reconstruction and replacement metrics at five sites; validation-selected single-coordinate associations with the pilot's five concept proxies for all methods and seeds (experiment log, 2026-12-02).
2. Exploratory diagnostics of 2026-12-10 on the same training and validation artefacts (experiment log, two entries of that date): activation spectra; ridge probes on activations and on SAE codes; concept collinearity; variance share of the cross-sectional mean in the target; regression of the pilot forecasts on trailing volatility terms; prediction drift under SAE replacement.
3. Training-period-only checks made while designing this study (`scripts/exploratory/diag_candidate_concepts.py`, `scripts/exploratory/diag_study2_proxies.py`): (a) with pooled linear predictors fitted on the first four fifths of the training period and scored on the last fifth, the 20-day log-volatility level has R-squared 0.566 from own volatility history and 0.564 after adding market volatility history, while 20-day relative log volatility has 0.322 and 0.633; (b) mean within-industry Spearman correlations among the proxies of Section 6.1 on training dates: T1 with T2 0.16, T1 with T3 0.01, T1 with C1 0.76, T1 with C2 0.31, C1 with C2 0.04, T2 with T3 -0.04.
4. The choice of relative volatility as the objective, of the 20-day horizon, and of the proxies in Section 6.1 was made after items 1 to 3 and is motivated by them. These choices are therefore not independent of the training and validation data. The validation split (2018 to 2020) has been used for selection in the pilot under a different target; it is used again here for selection only, never as evidence.
5. The test split (2021-01-01 to 2025-12-31) has not been read by any stage of the pilot or by any diagnostic. No forecast, activation, feature, proxy distribution, or association on those dates has been computed or viewed. Proxy and target arrays cached by the pilot cover those dates as a by-product of preparation; only counts of defined values were looked at.
6. No model has been trained for the relative-volatility objective as of this draft.

If anything further is inspected before approval, it is added here before the hash is taken.

## 2. Research questions and hypotheses

Exactly three research questions, unchanged from the pilot. The narrative is Discover, Interpret, Validate. Forecasting quality is a prerequisite, not a research question.

| ID | Research question | Hypotheses |
|---|---|---|
| RQ1: Sparse Feature Discovery | Can SAE decompose iTransformer's dense representations into sparse, information-preserving features? | H1 |
| RQ2: Semantic Interpretability | What temporal patterns and cross-variable relationships has iTransformer learned from historical time series? | H2a, H2b |
| RQ3: Functional Validation | Are the discovered features merely correlated with financial concepts, or does iTransformer actually use them when forecasting? | H3a, H3b |

Design principle. The forecasting objective is chosen so that one cross-variable computation is required by the arithmetic of the target: an industry's volatility relative to the cross-sectional average cannot be forecast well without information about the other industries, and in an iTransformer a variate token can receive that information only through attention. The study therefore tests the SAE on a case where the kind of cross-variable information the model needs is known in advance, and uses a twin model that cannot exchange information between tokens to measure how much of any cross-variable association is merely inferable from an industry's own history.

| Hypothesis | RQ | Scope | Confirmatory tests |
|---|---|---|---:|
| H1 | RQ1 | Sparse reconstruction with preserved forecasts | 0 (descriptive) |
| H2a | RQ2 | Temporal concept recovery: T1, T2, T3 | 3 |
| H2b | RQ2 | Context-attributable recovery of cross-variable concepts: C1, C2 | 2 |
| H3a | RQ3 | Targeted ablation against matched-magnitude random directions, five concepts weighted equally | 1 |
| H3b | RQ3 | Directional steering with signs fixed by the arithmetic of the target: T1, C1 | 2 |
| Total | | | 8 |

## 3. Data, splits, and target (fixed)

- Source, file, hash, period, and treatment of missing values: as in the pilot (`protocol.md`, Section 3). Kenneth R. French Data Library, 49 Industry Portfolios, daily, value-weighted; SHA-256 `b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520`.
- Splits by calendar date: train 1990-01-01 to 2017-12-31; validation 2018-01-01 to 2020-12-31; test 2021-01-01 to 2025-12-31. An origin belongs to a split only if the origin and all 20 target days lie in that split. Validation and test inputs may reach back into earlier splits.
- Input at origin t: the trailing 60 daily returns of the 49 industries, standardised with per-industry training mean and standard deviation. No per-window normalisation.
- Target (relative volatility, horizon 20): let `V(t,i) = log(sqrt(mean(r[t+1:t+21,i]**2)) + 1e-8)`. Then `Y(t,i) = V(t,i) - mean_j V(t,j)`, the mean taken over all 49 industries. By construction the target sums to zero across industries on every date. Models are optimised with MSE on `Y`.

## 4. Forecasting prerequisite

### 4.1 Models

- Full model: the pilot's iTransformer adaptation (hidden size 128, 3 post-norm blocks, 4 heads, feed-forward width 256, dropout 0.1, shared linear embedding of the 60-day window, no variate identity embedding) with one change required by the target: the output head is linear without the softplus, because the target is real-valued. Optimiser and schedule as in the pilot (AdamW, learning rate 1e-3, weight decay 1e-4, batch 64, up to 100 epochs, patience 10 on validation MSE, gradient clipping 1.0). Seeds 42 (primary), 123, 456.
- Twin model (self-only attention): identical architecture, parameter count, and training settings, with an attention mask that lets each token attend only to itself, applied in training and inference. Its token activations at every site are functions of that industry's own history only. This is verified by a unit test (changing other industries' inputs leaves a token's activations unchanged within 1e-6).
- Baselines on the same origins: zero forecast (the cross-sectional mean); persistence (trailing 20-day relative log volatility); own-history linear model (pooled least squares on own trailing log volatility over 5, 20, and 60 days); context-aware linear model (the same plus the cross-sectional means of those three terms).

### 4.2 Metrics

Pooled and per-industry MSE and mean absolute error on `Y`; out-of-sample R-squared relative to the zero forecast and to persistence. Differences use the paired moving-block bootstrap of Section 8. The loss is not a ranking-robust volatility loss in the sense of Patton (2011); this study makes no claim about volatility forecast rankings.

### 4.3 Readiness gate and context gate (validation only)

1. Readiness: the primary-seed full model has validation MSE below persistence.
2. Context: the full model has lower validation MSE than the twin for each of the three seeds, and the mean relative reduction is at least 5%.

If either fails, one tuning grid is allowed for both neural models (learning rate {3e-4, 1e-3}, dropout {0, 0.1}, weight decay {1e-4, 1e-3}; fixed order; the setting with the lowest validation MSE of the primary-seed full model wins, ties to the earliest), with the chosen setting used for both models and all seeds. If the context gate still fails, the study pauses: the finding that the iTransformer does not use cross-industry information for this objective is reported, and any further SAE analysis is exploratory. Performance against the context-aware linear model is reported whatever its sign. The researcher approves the gate record before activations are extracted.

## 5. Representations and sparse autoencoders (RQ1)

- Sites: `embedding`, `block1.post_attention`, `block1.output`, `block2.post_attention`, `block2.output`, `block3.output`. Primary sites: `block1.output` for temporal concepts (the first site after a nonlinearity); `block2.output` for cross-variable concepts and interventions (the first block output at which both an average of other industries' returns and an average of other industries' volatilities can have been formed; see limitation 2).
- Top-K SAE per site and model, shared across industries, dictionary 512, architecture and optimiser as in the pilot, with an auxiliary loss on dead latents after Gao et al. (2025) (a latent is dead if inactive for one epoch; auxiliary K 64; coefficient 1/32). K in {8, 16, 32} for the primary seed at all sites; replication seeds at the selected K at the two primary sites.
- Choice of K (validation, primary seed, primary site `block2.output`, full model): the smallest K in {8, 16, 32} for which the normalised prediction drift is at most 0.25, where drift is the RMS difference between forecasts with the site replaced by its reconstruction and clean forecasts, divided by the standard deviation of the clean forecasts. If none qualifies, K = 32. The rule uses no concept information. The selected K is used for every site, model, and seed in the confirmatory analysis; the other values are reported as sensitivity.
- Baselines on the same rows: raw neurons, PCA, dense autoencoder (512 ReLU units), and a Top-K SAE at the selected K on a randomly initialised, untrained full model (seed 42). A random dictionary control (a Top-K SAE at the selected K with frozen random unit-norm decoder directions, encoder equal to the decoder transpose, decoder bias equal to the training activation mean, and zero encoder bias; nothing is trained) is added at both primary sites of the trained full model.
- Metrics per site, model, and K: reconstruction R-squared relative to the training mean; realised L0; dead-feature ratio; relative MSE degradation under replacement; normalised prediction drift, pooled and per industry.

**H1 (descriptive, no p-value).** At the selected K and `block2.output` of the full model, on test: relative MSE degradation at most 10% and normalised prediction drift at most 0.25. Reconstruction R-squared is reported without a threshold, because the pilot showed that most activation variance is not forecast-relevant.

## 6. Concepts and semantic validation (RQ2)

### 6.1 Five primary concepts (proxies from raw decimal returns through origin t)

Let `S(t,i) = sum(r[t-19:t+1,i]**2)` and `L(t,i) = log(sqrt(S(t,i)/20) + 1e-8)`.

| ID | Concept | Information | Proxy |
|---|---|---|---|
| T1 | Historical volatility level | Own history, magnitude | `L(t,i)` |
| T2 | Downside share (directional) | Own history, direction | `sum(r**2 * 1[r<0]) / (S + 1e-12)` over the trailing 20 days |
| T3 | Shock concentration (extreme events) | Own history, unusual events | `max(r**2) / (S + 1e-12)` over the trailing 20 days |
| C1 | Market-wide volatility | Other industries, global | `mean over j != i of L(t,j)`, the LOO cross-sectional mean |
| C2 | Industry-group volatility | Other industries, local | mean of `L(t,j)` over the other members of i's group minus the mean over industries outside the group |

Groups for C2 are the pilot's (`configs/industry_groups.yaml`); C2 is defined for the 14 grouped industries. T2 and T3 are scale-free and are close to uncorrelated with T1 on training dates. C1 is strongly correlated with T1 (0.76 on training dates), because volatility has a common factor; this is the reason for the conditional, twin-referenced measure in Section 6.3. Proxies are never used to train a forecaster or an SAE.

Changes from the pilot's registry, with reasons: T2 (signed momentum) and T3 (maximum absolute return) are replaced by scale-free versions of the same ideas, because the originals were collinear with T1 or weakly related to an unsigned target. C1 and C2 change from return co-movement (correlation) to volatility of the market and of the industry group, because the relative-volatility objective requires information about other industries' volatility and gives the model no reason to encode return correlations. Trailing return correlation with the LOO market and trailing relative volatility `L(t,i) - mean_j L(t,j)` are exploratory proxies (Section 9).

### 6.2 Readouts and selection

For each concept, site, model, method (SAE, raw neurons, PCA, dense autoencoder), and seed:

1. Eligibility, on training rows: a coordinate must be nonconstant; SAE and random-dictionary features must be active on 1% to 95% of rows. SAE readouts are fitted at all six sites; the baseline methods at the two primary sites.
2. Ranking on training rows: coordinates are ranked by the absolute mean within-industry Spearman correlation with the proxy (for C1 and C2, the conditional version of item 4).
3. k-sparse readout: for k in {1, 2, 4, 8}, ordinary least squares from the top k ranked coordinates to the within-industry standardised proxy, fitted on training rows. A ridge readout on the whole code (and on the full activation, and on the industry's own scaled 60-day input window together with its squared values) is fitted the same way as a reference. No readout is fitted or re-ranked on validation or test.
4. Association score of a readout: mean over industries of the within-industry Spearman correlation between readout and proxy on the evaluation split. Conditional score (C1, C2): the same after rank-residualising both readout and proxy on T1, T2, and T3 within industry.
5. Validation is used to choose nothing in this section except to record scores; the confirmatory readout size is fixed in advance at k = 4. The manifest records rankings, coefficients, scores, activation rates, and hashes, and is approved by the researcher before the test stage.

### 6.3 Confirmatory hypotheses for RQ2 (primary seed, Top-K SAE at the selected K, k = 4)

- **H2a** (three tests): T1, T2, T3 at `block1.output` of the full model. Held-out association at least 0.30 (practical threshold) with Holm-adjusted p below 0.05 against zero.
- **H2b** (two tests): C1 and C2 at `block2.output`. Context-attributable association, defined as the conditional score in the full model minus the conditional score in the twin model (each with its own SAE and its own ranking), is at least 0.10 with Holm-adjusted p below 0.05 against zero.

### 6.4 Mandatory secondary outputs for RQ2

1. The recovery ladder: scores for k = 1, 2, 4, 8, the whole code, the full activation, and the raw input, for every method, concept, and site (primary seed), with paired block-bootstrap CIs for SAE minus each baseline at k = 4.
2. The untrained-model control at both primary sites.
3. Layer profile of the conditional C1 and C2 scores across all six sites in both models. At `embedding` the two models are expected to agree, since neither token has seen other industries.
4. Cross-concept selectivity matrix of the selected readouts; activation rates; per-seed results.
5. Attention analysis in the full model: correlation between attention weights (block 1 and block 2, averaged over heads) and trailing pairwise return correlations and volatility similarity. Descriptive.
6. Inference-time masking: the trained full model run with the self-only attention mask applied at inference only, with its forecast accuracy and its conditional C1 and C2 scores (same SAE, same readouts). This is an intervention on the full model, reported beside the retrained twin and not a substitute for it.
7. Position relative to prior probing work: Kim and Kim (2026) report that probe accuracy for volatility and for a cross-variate label in iTransformer rises mainly at the attention sublayer, and describe their iTransformer findings as representational. The twin contrast and the feature-level interventions here are the parts that go beyond that result.

## 7. Interventions (RQ3)

- Operation, examples, random-direction and matched-feature controls, and measures: as in the pilot (`protocol.md`, Section 7), at `block2.output` of the full model, primary seed, on the top-ranked (k = 1) SAE feature of each concept, with orientation `s` equal to the sign of its training association. Instrumentation controls: the twin model (a single-token change must leave all other forecasts unchanged within 1e-6) and a single-token change at `block3.output`.

**H3a** (one test). As in the pilot: the equal-weight mean over the five concepts of (targeted `all` effect at alpha = -1 minus the mean `all` effect of 20 random directions on the same examples) is positive with Holm-adjusted p below 0.05.

**H3b** (two tests). Signs are fixed by the definition of the target, own volatility minus the cross-sectional mean. For the T1 feature: the mean over examples of `s * (yhat_self(alpha=+1) - yhat_self(alpha=-1))` is positive. For the C1 feature: the mean of `-s * (yhat_self(alpha=+1) - yhat_self(alpha=-1))` is positive (raising a market-volatility feature in a token should lower that industry's relative forecast). Each with Holm-adjusted p below 0.05. Random-direction responses and all alpha levels are reported.

Secondary: a difference-of-means direction for each concept (mean activation on the top minus bottom training quintile of the proxy) as a supervised steering baseline; source-by-target effect matrices.

## 8. Statistical analysis

As in the pilot (`protocol.md`, Section 8), with these changes: the confirmatory family is the eight p-values of Section 2, Holm-corrected together; practical thresholds are 0.30 (H2a), 0.10 (H2b), and zero (H3a, H3b); the paired moving-block bootstrap (block 60 trading days, 2,000 resamples, seed 2026, whole cross-sections) resamples the same dates for the full and twin models in H2b. Sensitivity with block lengths 30 and 120. Primary inference uses seed 42; seeds 123 and 456 are descriptive replications.

## 9. Supporting and exploratory analyses (not confirmatory)

1. Synthetic positive control. Simulated panels of 49 series with known volatility structure, run through the same pipeline and objective: `r(t,i) = exp(f(t) + g(t,i)) * e(t,i)`, with `f` a common first-order autoregressive log-volatility factor and `g` idiosyncratic ones. Condition A (common factor present): the market volatility state is a known latent and context is useful. Condition B (no common factor): the cross-sectional mean is nearly constant and context is useless. Reported: context gain of the full over the twin model, and context-attributable association with the true latent factor, in both conditions. Parameters and seeds are fixed in `configs/study2_synth_a.yaml` and `configs/study2_synth_b.yaml` before the runs. The true common factor is scored as an additional proxy, conditional on the own-history proxies.
2. Walk-forward fold replications (mandatory, secondary). The whole procedure (forecasters, twin, gates, SAEs, rankings, readouts, the eight statistics) is repeated from scratch on two earlier expanding-window folds, primary seed: fold 1, train 1990 to 2003, validate 2004 to 2006, evaluate 2007 to 2010; fold 2, train 1990 to 2010, validate 2011 to 2013, evaluate 2014 to 2017. Fold 3 is the main split of Section 3 and is the only confirmatory one. Folds 1 and 2 lie inside the pilot's training period, so they are robustness checks of whether the conclusions hold in other market regimes, not independent confirmation; their results are reported beside fold 3 with the same statistics and are not pooled into the confirmatory family.
3. The pilot's volatility-level model as an illustrative reference (different horizon; not a controlled comparison).
4. Exploratory proxies: trailing relative volatility; trailing correlation with the LOO market; the pilot's five proxies. Any other feature, proxy, grouping, K, or site examined after the locked tests is exploratory and labelled as such.

## 10. Order of operations and locks

1. Protocol approval before any model of this study is trained.
2. Forecast readiness and context gate record approved before activation extraction.
3. Models, SAEs, rankings, and readouts fitted on train; K and all recorded scores from validation.
4. Selection manifest approved; hashes checked at test time.
5. One locked evaluation on test. No retuning from test results.

All training and evaluation run on the Wulver cluster. Every stage marker records its Git commit; code changes after approval are logged in `amendments.md`.

## 11. Limitations to keep in view

1. Known requirement, not known implementation. The target requires information about other industries' volatility; it does not dictate that the network represents it as one direction, or as the proxy C1 exactly. Failure of H2b with a passed context gate would mean the information is used but not recovered by a small set of SAE features, which is itself the informative negative result.
2. Depth of computation. The embedding is linear in returns, so the first attention layer can average other industries' returns but not their volatilities; an average of volatilities needs one nonlinearity before attention and can first exist after the second attention layer, while the volatility of the average return can exist after the first block. C1 as defined is the former. The primary site `block2.output` admits both routes; the layer profile (Section 6.4, item 3) describes which appears where and is not a confirmatory test.
3. Self-inference. C1 is largely predictable from an industry's own volatility. The conditional score removes the part explained by T1, T2, and T3, and the twin model removes what remains inferable from the own 60-day window. Neither is a causal identification.
4. The twin is a different trained network with its own SAE. Differences between the models may reflect optimisation as well as access to context; three seeds give a descriptive sense of that variability.
5. Selection history. The design was chosen after seeing pilot results on training and validation data (Section 1). Only the test period is untouched.
6. Overlap. Targets overlap for 19 of 20 days between adjacent origins; with blocks of 60 days there are about 12 blocks in validation and 20 in test, so intervals are coarse.
7. One dataset, one architecture. Claims are limited to this setting.
8. An intervention effect is evidence about the network, not about economic causality.

## 12. References

- Liu et al. (2024). "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting." International Conference on Learning Representations (ICLR).
- Gao et al. (2025). "Scaling and Evaluating Sparse Autoencoders." ICLR.
- Kantamneni et al. (2025). "Are Sparse Autoencoders Useful? A Case Study in Sparse Probing." International Conference on Machine Learning (ICML).
- Kim and Kim (2026). "Tokenization and Architecture Jointly Allocate Component Roles in Time Series Transformers." Conference on Neural Information Processing Systems (NeurIPS).
- Roy et al. (2026). "Mechanistic Interpretability of Mamba's Selective Gate in Financial Markets: A Leakage-Controlled Study." Pattern Recognition.
- Heap et al. (2026). "Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers." ICLR.
- Patton (2011). "Volatility Forecast Comparison Using Imperfect Volatility Proxies." Journal of Econometrics.
- Kenneth R. French Data Library, 49 Industry Portfolios.
