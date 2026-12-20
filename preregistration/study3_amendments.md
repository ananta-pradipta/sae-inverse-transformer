# Study 3 development record: decisions and amendments

Study 3 has no approved confirmatory protocol. Its operative development plan is `docs/DS733_Study3_Simplified_Revision3_Plan.md`. This file records, prospectively and with the knowledge state at the time, every decision that changes the plan. All Study 3 results are exploratory.

## 2026-12-11, D1: approval of the forecast gate criteria and of the C2 definition

Recorded before any forecaster was trained. The researcher confirmed on Discord (message of 08:38 UTC, in reply to an explicit request) the forecast gate of Section 2 of the plan and the definition of C2 as the population standard deviation of the 48 trailing 60-day pairwise correlations.

## 2026-12-11, D2: outcome of the forecast gate (target A, mean future 20-day correlation)

Wulver job 1770971. The main run failed: the full model did not beat the self-only twin on every seed (relative gains -1.8%, +4.3%, +1.5%; mean 1.3%, required 5%). Work on the main run stopped at the gate. Details in `results/experiment_log.md`.

## 2026-12-11, D3: two alternative targets (researcher decision "Try C", 09:07 UTC)

**Knowledge state.** Written after seeing the validation forecast metrics of target A on the main split, both folds, and both simulated controls, and before any run of the targets below. No activation has been extracted and no dictionary trained in Study 3.

**Candidates (fixed; no others will be tried under this decision).**

1. `relative_mean_future_corr`, horizon 20: `y[t,i] - mean_j y[t,j]`, where `y` is target A. Rationale: on 2018 to 2020 the 60-day persistence of target A (0.0537) was worse than the validation variance of the target (0.0489), so the market-wide level was not forecastable there, while the per-industry training mean was the best forecast (0.0424), so differences between industries were.
2. `mean_future_corr`, horizon 60: target A over the next 60 trading days. Rationale: lower sampling noise of the realised correlation.

**Unchanged.** Dataset, splits, lookback 60, architecture, optimiser, seeds, the five concepts, the gate criteria and their thresholds (full beats both persistence references in mean over seeds; seed 42 beats the stronger; full beats the twin on every seed with mean relative gain of at least 5%), and every downstream stage.

**References for candidate 1.** The persistence, exponentially weighted, and context-ridge references use the same quantities with the cross-sectional mean removed on each date. A "twin, centred afterwards" row is reported for information and is not part of the gate.

**Rule.** Each candidate is run once through `prepare` and `forecast` on the main split (three seeds) and on both folds (seed 42, for information). If exactly one passes the gate on the main split it is proposed to the researcher; if both pass, candidate 1 has priority because it keeps the 20-day horizon; if neither passes, work stops and the result is reported. Proceeding past the gate still requires the researcher's approval of the gate record.

**Disclosure.** The candidates were chosen after a failed gate on the same validation years. A pass under this decision is post hoc and is reported as such.

## 2026-12-11, D4: outcome of decision D3

Wulver job 1770991. Neither candidate passed the gate on the main split.

- Candidate 1 (relative, 20 days): the full model beats the twin on every seed by 39% (0.0114, 0.0115, 0.0114 against 0.0188, 0.0188, 0.0187) but does not beat 60-day persistence (0.0110); seed 42 full minus 60-day persistence +0.0004 (interval -0.0002 to 0.0010). Fold 1 fails the same way (0.0107 against 0.0102); fold 2 passes narrowly (0.0088 against 0.0088).
- Candidate 2 (60-day horizon): the full model is worse than the twin on every seed (0.0402, 0.0395, 0.0405 against 0.0332, 0.0337, 0.0337).

By the rule of D3, work stops and the result is reported. No third candidate is tried. Any continuation requires a new, explicit decision by the researcher, recorded below before it is acted on.

## 2026-12-11, D5: exploratory continuation on the relative target (Revision 4)

**Plan.** `docs/DS733_Study3_R4_Exploratory_Implementation_Plan.md`, with the analyst review `reviews/study3_r4_plan_review_2026-12-11.md`.

**Approval.** The researcher replied "Ok go" on Discord at 10:25:25 UTC to a message that asked for three things explicitly: (1) approval of the exception, (2) the decision to report the within-industry and the per-date cross-sectional scores with equal standing for C1 and C2 on the relative target, (3) permission to commit the Study 3 code. The analyst reads the reply as approval of all three, with the analyst's recommendation for item 2.

**Knowledge state.** Recorded before any Study 3 activation was extracted. Known at this point: the validation forecast metrics of all three targets, and the error decomposition of the relative-target forecasts (the context gain is between industries; logged the same day).

**What is authorised.** Interpretation stages on the frozen relative-target forecasters of job 1770991 (main split, three seeds; folds with seed 42), on training and validation origins only, although persistence conditions (a) and (b) of the gate failed. The gate record is not changed; the exception is stored separately in `preregistration/study3_overrides.json` and is bound to the hash of that gate record. No override for target A or the 60-day target on real data. No further target search. No test or fresh holdout.

**Changes relative to Revision 3.**
- C1 on the relative target is the trailing 60-day mean correlation minus its cross-sectional mean on each date. C2 is unchanged and uses the uncentred row mean. Absolute C1 is kept as a labelled descriptive variant (`C1_ABS`), not a sixth concept. Simulated runs use absolute C1.
- Readout sizes 1, 2, 4, 8 and all; k = 4 remains the primary budget.
- For C1 and C2, two scores are reported with equal standing on the same frozen readouts: the within-industry conditional rank correlation over dates (Study 2 convention) and the mean per-date cross-sectional rank correlation. Stated in advance: a high cross-sectional score with a low within-industry score indicates features that encode which industry a token is, not how its co-movement changes.
- Added outputs: probes of the SAE reconstruction error, self-attention weight by head, the size of the attention output minus the peer message, the forecast error decomposition, C2 in the peer-shift check, and the split of intervention effects into between-industry and within-industry terms.

**Deviations from the Revision 4 text, stated before running.** Full linear probes are computed in the probe stage, after the dictionaries are trained, and not in the audit; no choice depends on them. Block-length sensitivity (30 and 120) is computed on the main split only. Steering is reported for both signs of the native contribution without re-orienting by the probe sign. The optional error decomposition of target A is not run.

**Disclosure.** The exception and the relative C1 definition are validation-informed. All results are exploratory and descriptive; no p-values and no hypothesis decisions are produced.
