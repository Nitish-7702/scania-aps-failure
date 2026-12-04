# Technical evidence — APS Failure at Scania Trucks

> **Revised copy (follow-up stage, 24 Nov 2026).** The original, unedited version is preserved at
> `archive/original_run_2026-11-24/technical_evidence.md`. Changes in this copy, all marked **[Revised]**:
> (a) the threshold comparison now separates additional *inspections* (flagged records) from additional *false
> alarms* — the original text said "525 more inspections" and "1,662 more inspections", which were in fact the
> increases in false alarms; (b) the description of the cross-fitted estimate is made more precise; (c) the
> missing-indicator limitation now points to the follow-up experiment; (d) final accuracy pass: two statements
> asserting that the model memorises training records and that its scores are not calibrated are replaced, because
> the project contains no calibration evidence (marked **[Revised – final pass]**). Numbers in this file still refer
> to the archived original run unless stated otherwise; follow-up results are in `report_evidence.md` and
> `outputs/followup/`.
>
> **Paths [Revised – final pass]:** in this revised project, paths below of the form `outputs/...` mean the original
> run's folder `archive/original_run_2026-11-24/outputs/...`. The fresh refit regenerated the same results in
> `outputs/rerun_original_pipeline/...` (score files at 17 significant digits; corrected threshold field names).

Factual record of what was done and measured, kept for writing the formal report later. It is not the report.
Every number below comes from a file in `outputs/` produced by `src/aps_analysis.py` (equivalently the executed
notebook `notebooks/aps_analysis.ipynb`). "Section" refers to the notebook headings. Costs are in challenge units,
not currency. British English.

## 0. Problem as addressed

* **Decision supported.** For a truck record (from a truck that has a failure of some kind), should the workshop
  run an APS inspection? Flagging a record that is not an APS fault costs 10 units (unnecessary check); not
  flagging an APS fault costs 500 units (missed fault that "may cause a breakdown"). Total cost = 10 × FP + 500 × FN,
  with `pos` as the positive class. Cost values were asserted in code against the original description text
  (`Cost_1 = 10 and cost_2 = 500`, Section 1).
* **Class definitions (source).** `pos` = failures of a specific component of the APS. `neg` = trucks with failures of
  components *not related to* the APS. The negative class is not "healthy trucks"; any deployment population with
  healthy trucks would differ from the training population.
* **What a record is.** Anonymised operational data from heavy Scania trucks in everyday use, "a subset of all
  available data, selected by experts". The source does not state the time window, whether readings precede the
  failure, or whether several records come from one truck. There is no identifier column. The data therefore do
  not establish *when* a truck will fail.
* **Source and attribution.** UCI ML Repository, dataset 421, DOI 10.24432/C51S51; creator Scania CV AB; donors
  Tony Lindgren and Jonas Biteus; dataset date September 2016; IDA 2016 Industrial Challenge.
  **Licences:** UCI page lists CC BY 4.0; the files in the ZIP carry "Copyright (c) 2016 Scania CV AB" under the GNU
  GPL v3 or later. These are two different statements and both are recorded.

## 1. Decision record

Format: **Issue or question | Observed evidence | Options considered | Decision and reason | Measured consequence |
Remaining limitation | Notebook section or output file.** "Run" marks an option that was actually executed;
"considered" marks one that was reasoned about but not executed.

### 1.1 Data integrity and schema

| Field | Record |
|---|---|
| Issue | Do the files match the documented schema, and can they be parsed without editing? |
| Observed evidence | Each CSV starts with a 20-line GPL notice; header `class,…` is on line 21 of both files. Parsed: train 60,000 rows (59,000 `neg`, 1,000 `pos`); test 16,000 rows (15,625 `neg`, 375 `pos`); 171 columns each (1 target + 170 predictors); identical names and order; all 170 predictors numeric after treating only `na` as missing. ZIP SHA-256 `5504d040…db89`. |
| Options considered | Hard-code `skiprows=20` (considered); search for the first line beginning `class,` (run). Default pandas NA tokens (considered) vs `na` only with `keep_default_na=False` (run). |
| Decision and reason | Search for the header and parse `na` only, so the code fails loudly if the preamble changes and no other token is silently turned into missing. Read directly from the ZIP; source files untouched. |
| Measured consequence | All assertions passed; no discrepancy to investigate. Two irregular column names exist in the source (`am_0`, `ec_00`); kept exactly as given. |
| Remaining limitation | The test counts (375 `pos`) are documented on UCI; the original description file states only "16000 examples" for the test set. |
| Section / output | Section 1; `outputs/schema_check.json` |

### 1.2 Class imbalance and dataset size

| Field | Record |
|---|---|
| Issue | 1.67 % of training records are positive. How much data is needed? |
| Observed evidence | 1,000 positives in 60,000. A seeded random 5,000-row sample holds 95 positives (expected 83); 1,000 rows hold 19 (expected 16.7); with 5-fold CV that is ~17 or ~3 positives per validation fold. With all 60,000 rows each validation fold has exactly 200 positives (stratified). |
| Options considered | Sub-sample for speed (considered, rejected); undersample negatives / SMOTE (considered, not run); class weights (considered, not run); use all data and handle the cost asymmetry through the decision threshold (run). |
| Decision and reason | Use all 60,000 training records. Full 5-fold CV of the whole grid took ~7 minutes on 2 CPU cores, so reduction bought nothing and would have cut positives per fold from 200 to a handful, making fold costs dominated by a few FN at 500 units each. Imbalance is handled by cost-based threshold selection, which acts directly on the 50:1 cost ratio. |
| Measured consequence | Accuracy is misleading here: flagging nothing scores 98.3 % OOF accuracy (97.7 % on test) at cost 500,000 (test 187,500). The default 0.50 threshold under-flags: recommended model OOF cost 124,710 at 0.50 vs 34,330 at the tuned threshold. |
| Remaining limitation | Resampling and class-weighting were not run, so no measured claim can be made about whether they would help. |
| Section / output | Section 2; `outputs/tables/eda_subsample_positives.csv`, `cv_benchmarks.csv` |

### 1.3 Missing data

| Field | Record |
|---|---|
| Issue | How to treat `na` values? |
| Observed evidence | 850,015 of 10,200,000 predictor cells missing (8.33 %). Only **591 of 60,000 training rows are complete (76 pos, 515 neg)**; 59,409 rows have at least one gap. 169 of 170 predictors have missing values (only `aa_000` is always present); 8 predictors are > 50 % missing and 24 are > 20 % missing. Missing measurements per record: `neg` mean 13.9 / median 8; `pos` mean 29.2 / median 20.5; 28 % of positives vs 5 % of negatives miss ≥ 50 measurements. Missingness is class-dependent in **both directions**: in `bm_000`–`br_000` 67–83 % of negatives but only 7–9 % of positives are missing (positive rate 0.2 % when missing vs 4.5–8.5 % when present), while in many mid-range predictors positives are missing far more often (figure 02). `ab_000` and `cr_000` are 77 % missing in both classes. Missing patterns cluster: the five most frequent full patterns cover 10,286, 8,854, 8,478, 3,485 and 2,949 rows. |
| Options considered | Complete-case deletion (evaluated by count only: keeps 591 rows / 76 positives; dropping predictors > 50 % missing first still keeps only 20,915 rows / 183 positives; > 5 % missing keeps 55,936 rows / 596 positives but discards 42 predictors) — rejected. Drop high-missing predictors — rejected because their missingness is predictive. Median imputation inside folds for LR (run). Native NaN handling in boosting (run). Missing-indicator columns for LR (considered, not run). Row-level missing count (run, Q1). |
| Decision and reason | Keep all rows and all predictors with varying values. LR: median imputation fitted on the training fold only (pipeline). Boosting: native NaN routing, no imputation. Test whether an explicit missing count adds value (Q1). |
| Measured consequence | See Q1 (section 2). Missing count lowered cross-fitted boosting cost from 36,410 to 35,290 and raised LR cost from 46,030 to 48,720. |
| Remaining limitation | Median imputation erases the strong "is missing" signal for LR unless indicators are added; indicators were not tested in the original run, which may understate LR. **[Revised]** Tested in follow-up 2 (nested CV, training data only): see `report_evidence.md` and `outputs/followup/lr_indicator_nested_summary.json`. Why values are missing is undocumented. |
| Section / output | Section 2; `eda_missing_by_predictor.csv`, `eda_missing_per_record_by_class.csv`, `eda_complete_case_scenarios.csv`, figures 01, 02 |

### 1.4 Genuine zeros, constant / near-constant predictors, `cd_000`, duplicates, unusual values

| Field | Record |
|---|---|
| Issue | Which predictors or rows should be removed? |
| Observed evidence | Zeros are genuine and common: 3,255,175 observed cells equal 0; median predictor has 13.2 % of observed values at zero; zeros were never converted to missing. **`cd_000`**: the only observed value is 1,209,600 in every non-missing record; 676 records are missing it (43 pos, 633 neg; positive rate 6.4 % when missing vs 1.6 % when present) — the value is constant but its presence varies and is class-associated. 15 further predictors have one value (always 0) in ≥ 99 % of observed records, but their rare non-zero values are often strongly class-associated (e.g. `ag_000`: 97 of 196 non-zero records positive; `ay_009`: 207 of 540; `au_000`: 26 of 61). No negative values; 165 predictors integer-valued. Extreme right skew (median skewness 17.5; 114 predictors > 10; maximum observed value 8,584,297,742 in `ad_000`; 88 predictors have max > 10 × their 99th percentile). Rows with any value above a predictor's 99.9th percentile: 2,614, of which 25.8 % are positive vs 0.57 % of other rows. Exact duplicate rows: 0 (also 0 duplicates on predictors alone). |
| Options considered | Drop near-constant predictors (considered, rejected on the evidence above); remove outliers by percentile/z-score (considered, rejected); drop `cd_000` entirely (run) vs keep as a missingness flag for boosting (considered, not run). |
| Decision and reason | Drop only `cd_000` as a model input (no variation in observed value). Its missingness still enters through the row-level missing count. Keep all near-constant predictors and all extreme values: the rare non-zero and extreme values are disproportionately positive, so removing them would remove fault signal. Use `log1p` for LR (tested, see 1.6) instead of clipping. No de-duplication needed. |
| Measured consequence | Model inputs: 169 predictors (170 with the missing count). |
| Remaining limitation | Without physical meanings, an extreme value cannot be classed as a sensor error or a genuine event; it is retained, not validated. A separate `cd_000` missingness flag was not tested. |
| Section / output | Section 2; `eda_predictor_summary.csv`, `eda_near_constant_predictors.csv`, `eda_summary.json`, figure 03 |

### 1.5 Feature selection, correlation and anonymisation

| Field | Record |
|---|---|
| Issue | Should features be filtered, and what can be said about them? |
| Observed evidence | Seven identifiers (`ag, ay, az, ba, cn, cs, ee`) have ten bins each = 70 columns, consistent with the source's "7 histogram variables"; mapping inferred from names. Rank correlations: 178 of 14,192 predictor pairs have abs(ρ) > 0.95, 19 > 0.99; e.g. `bv_000`, `cq_000`, `bu_000`, `bb_000` are mutually ρ ≈ 1.000; `aa_000`–`bt_000` ρ = 0.99999; `ah_000`–`bg_000` ρ ≈ 1.000. Strongest univariate rank associations with `pos`: `ag_001` (0.43), `cn_000` (0.32), `ag_002` (0.29), `ai_000` (0.28), `ay_009` (0.27). |
| Options considered | Correlation filter / univariate filter (considered, not run); keep all (run). |
| Decision and reason | No data-derived filter: it would need refitting inside each fold, and boosting is robust to redundant inputs while L2 shares weight among collinear inputs. Keeping all avoids a leakage risk and one more tuned choice. |
| Measured consequence | Collinearity is visible in LR: highly correlated predictors take opposite-signed coefficients (`ci_000` +1.22 vs `cb_000` −1.14; `bt_000` +1.01 vs `bi_000` −0.99), so individual LR coefficients are not interpretable as effects. |
| Remaining limitation | Anonymisation means no feature can be given a physical meaning, unusual values cannot be checked against engineering limits, and generalisation to other fleets, truck models or periods cannot be argued from domain knowledge. A filtered feature set was not tested. |
| Section / output | Sections 2 and 5; `eda_top_correlated_pairs.csv`, `eda_top_univariate_associations.csv`, `logistic_regression_coefficients.csv`, `data_dictionary.csv` |

### 1.6 Model choice and hyper-parameters (Q2)

| Field | Record |
|---|---|
| Issue | Which model family and settings, chosen from training data only? |
| Observed evidence | 5-fold stratified CV (seed 42; 11,800 neg + 200 pos per fold), identical folds for all 14 configurations. Cross-fitted total cost (lower is better): **LR raw** C=0.01/0.1/1: 58,420 / 63,780 / 64,040; **LR log1p** C=0.01/0.1/1: 50,000 / **46,030** / 47,640. **HGB** lr=0.05 leaves 15/31/63: 38,070 / 43,100 / **36,410**; lr=0.1 leaves 15/31/63: 43,890 / 42,880 / 38,680. OOF AP: best LR 0.809, best HGB 0.901. No convergence warnings in any fit (LR lbfgs used 31–124 iterations against a 3,000 cap). One genuine instability: HGB lr=0.1, 15 leaves had fold AP 0.60 and 0.68 in folds 3–4 vs 0.88–0.90 elsewhere (pooled AP 0.747). |
| Options considered | LR with raw vs log1p inputs × C ∈ {0.01, 0.1, 1} (run); HGB with learning rate ∈ {0.05, 0.1} × max leaves ∈ {15, 31, 63}, 200 iterations, no early stopping (run). Larger grids, early stopping, class weights (considered, not run). |
| Decision and reason | Selection rule fixed in advance: lowest total cross-fitted cost (ties: lower pooled cost, then simpler). Selected LR C=0.1 log1p and HGB lr=0.05 / 63 leaves. log1p was adopted for LR because it measurably reduced cost at every C (e.g. 63,780 → 46,030 at C=0.1). After Q1, the recommended model is **HGB lr=0.05, 63 leaves + missing count**, cheaper than the best LR in **all 5 folds** (fold differences −980, −3,900, −2,900, −1,030, −1,930; mean −2,148, SD 1,255). |
| Measured consequence | Test (frozen thresholds): HGB 7,900 vs LR 14,850. |
| Remaining limitation | Grids are small; best HGB sits at the edge (63 leaves), so larger trees were not explored. HGB lr=0.05/31 leaves did worse than both 15 and 63, so the grid surface is noisy and the margin between HGB settings (36,410 vs 38,070) is within fold variation. Fitted-training cost of the final HGB at 0.50 is 0. **[Revised – final pass]** The model separated the fitted training cases at the default threshold. Its score calibration was not evaluated, and the operating threshold should be revalidated after retraining. Comparison is observational: it shows which pipeline performed better here, not why. |
| Section / output | Sections 3, Q2; `cv_grid_results.csv`, `cv_grid_fold_results.csv`, `q2_model_comparison_folds.csv`, `q2_model_comparison_summary.json`, figure 05 |

### 1.7 Threshold choice (Q3)

| Field | Record |
|---|---|
| Issue | Default 0.50 or a cost-selected threshold? |
| Observed evidence | Exhaustive search over distinct OOF scores; rule *flag if score ≥ t*; tie-break lowest cost → fewest FN → highest t; reported t is the midpoint to the next lower score. Search verified against brute force in code. Selected thresholds: HGB + count 0.00048; LR 0.0287. Cross-fitted per-fold HGB thresholds were 0.0005–0.0006, i.e. stable across folds. |
| Options considered | 0.50 (run), cost-optimal OOF threshold (run). Probability calibration before thresholding (considered, not run). |
| Decision and reason | Use the OOF cost-optimal threshold, because the asymmetric cost (50:1) makes 0.50 far too conservative. |
| Measured consequence | Validation (pooled OOF, recommended model): moving 0.50 → 0.00048 raises flagged records from 823 to 2,699: **1,876 additional inspections**, of which **214 additional faults caught** (TP 752 → 966) and **1,662 additional false alarms** (FP 71 → 1,733); cost **124,710 → 34,330 (−90,380)**. Cross-fitted: 124,710 → 35,290; cheaper in 5/5 folds. **Test**: flagged records 305 → 910: **605 additional inspections** = **80 additional faults caught** (TP 290 → 370) + **525 additional false alarms** (FP 15 → 540); cost **42,650 → 7,900 (−34,750, −81.5 %)** = 80 × 500 saved − 525 × 10 spent. **[Revised]** |
| Remaining limitation | **[Revised – final pass]** The selected value is a model score cut-off in the extreme low tail of the score distribution; score calibration was not evaluated, and was tuned on fold models trained on 48,000 records but applied to a model refit on 60,000; it worked on the test set but its stability under retraining or new data is not established. Threshold sensitivity is in `threshold_sensitivity_recommended.csv` (see 1.9). |
| Section / output | Q3; `q3_threshold_validation.json`, figure 04, `final_test_comparison.csv` |

### 1.8 Leakage prevention and validation design

| Field | Record |
|---|---|
| Issue | Are reported estimates honest? |
| Observed evidence / design | (1) Test file used only for schema and count checks until `frozen_choices.json` was written; then one prespecified set of comparisons. (2) Imputation medians and scaling fitted inside each training fold via `Pipeline`. (3) The missing count is a per-row count with no fitted parameters. (4) No data-derived feature filter. (5) Same saved fold assignment for every experiment (`cv_fold_assignment.csv`). (6) Two validation estimates: *pooled OOF* (threshold tuned and scored on the same OOF scores — optimistic) and *cross-fitted* (each fold's threshold tuned on the pooled OOF scores of the other four folds). **[Revised]** The cross-fitted estimate never uses fold *k*'s records to choose fold *k*'s threshold, but it is not nested: fold *k*'s labels helped train the models that produced the other folds' scores. Follow-up 2 uses a fully nested design for the logistic experiment. (7) Always-negative check on test gave TN 15,625 / FP 0 / FN 375 / TP 0 / cost 187,500 as required. |
| Options considered | Nested CV for hyper-parameters (considered, not run, for run time). |
| Decision and reason | Model, settings, feature set and threshold all chosen on cross-fitted training-data results. Hyper-parameters and the Q1 choice were selected on the same cross-fitted results they are reported with, so those CV figures carry **selection optimism**; the test result is the only independent estimate. |
| Measured consequence | Recommended model: pooled OOF 34,330 (572 per 1,000) → cross-fitted 35,290 (588 per 1,000) → test 7,900 (494 per 1,000). The test cost per 1,000 is lower than the CV figure, so no sign of optimism showing up as test degradation in this single split. |
| Remaining limitation | One test split of 375 positives: each missed fault moves cost by 500, so test cost has wide uncertainty that is not quantified here (no bootstrap was run). |
| Section / output | Sections 3–5; `frozen_choices.json`, `final_results_all_splits.csv` |

### 1.9 Threshold sensitivity (reported after freezing; nothing re-chosen)

Recommended model, frozen threshold multiplied by 0.25–4 (`outputs/tables/threshold_sensitivity_recommended.csv`):

| Multiplier | Threshold | CV pooled OOF: FN / FP / cost | Test: FN / FP / cost |
|---|---|---|---|
| 0.25 | 0.00012 | 22 / 3,151 / 42,510 | 2 / 1,024 / 11,240 |
| 0.5 | 0.00024 | 32 / 2,326 / 39,260 | 4 / 739 / 9,390 |
| **1 (frozen)** | **0.00048** | **34 / 1,733 / 34,330** | **5 / 540 / 7,900** |
| 2 | 0.00096 | 51 / 1,305 / 38,550 | 11 / 390 / 9,400 |
| 4 | 0.00192 | 62 / 1,021 / 41,210 | 16 / 289 / 10,890 |

Halving or doubling the threshold raises test cost by about 1,500 (≈ 19 %) but every value in the table remains below
the best logistic-regression result (14,850) and far below both benchmarks. The cost curve is shallow around the
optimum (figure 04), so the recommendation does not depend on hitting the threshold exactly; it does depend on the
threshold being of the right order of magnitude for *this* fitted model, which must be re-established after any retraining.

### 1.10 Execution and convergence

| Field | Record |
|---|---|
| Issue | Did anything fail or need adjusting? |
| Observed evidence | No convergence warnings (LR max 124 iterations of 3,000 allowed). No run errors in one script run and three clean-kernel notebook executions. Run time ≈ 7 min 15 s on 2 CPU cores. Two genuine corrections were made during development, both to presentation, not to methods or numbers: the first version of figure 02 had a title stating that positives are missing more often in the sparsest predictors, which the data contradict for `bm_000`–`br_000`; and the first threshold figure used a grid starting at 0.001, which did not show the boosting optimum (0.00048). Both were fixed and the notebook re-executed; all tables were byte-for-byte identical across runs (compared programmatically). Out-of-fold and test scores were added to the saved outputs in the final run. |
| Remaining limitation | Determinism verified on one machine/library set only. |
| Section / output | All; `environment.json` |

## 2. Error analysis and predictor interpretation (recommended model, test set)

* **Missed faults (5).** All five had scores below 0.0003 (0.00001–0.00025); only one was within a factor of two of
  the threshold. They had a median of 16 missing measurements vs 25 for caught faults. These are faults the model
  ranks as looking like ordinary non-APS failures; lowering the threshold far enough to catch them would trigger
  many more inspections (see sensitivity table).
* **False alarms (540).** Median score 0.0023 (just above threshold); 15 had scores ≥ 0.5, i.e. confidently wrong.
  False alarms average 30.6 missing measurements, similar to true faults (30.4) and well above correctly
  unflagged records (13.3) — consistent with heavy missingness being a shared trait of positives and of the
  records the model confuses with them.
* **Influential predictors (permutation importance on test, drop in average precision, 5 repeats):** `ay_008`
  0.013, `aa_000` 0.012, `bj_000` 0.011, `ai_000` 0.010, `ci_000` 0.009, `ag_001` 0.008, `ag_002` 0.007,
  `ay_006` 0.006. Five of the top 15 are inferred histogram bins (`ay`, `ag`). The drops are small because many
  predictors are near-duplicates (section 1.5): shuffling one leaves its correlates intact, so importance is
  spread and understated. These are **observed associations within this dataset**; no physical explanation can
  be given because the meaning of every predictor is undisclosed.

## 3. Final test comparison (frozen; `outputs/tables/final_test_comparison.csv`)

| Approach | Threshold | TP | FP | FN | TN | Cost | Cost / 1,000 | Precision | Recall | F1 | AP | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Flag no records | – | 0 | 0 | 375 | 15,625 | 187,500 | 11,718.8 | 0.000 | 0.000 | 0.000 | – | 0.977 |
| Flag every record | – | 375 | 15,625 | 0 | 0 | 156,250 | 9,765.6 | 0.023 | 1.000 | 0.046 | – | 0.023 |
| LR C=0.1 log1p | 0.50 | 252 | 35 | 123 | 15,590 | 61,850 | 3,865.6 | 0.878 | 0.672 | 0.761 | 0.868 | 0.990 |
| LR C=0.1 log1p | 0.0287 | 355 | 485 | 20 | 15,140 | 14,850 | 928.1 | 0.423 | 0.947 | 0.584 | 0.868 | 0.968 |
| LR + n_missing (Q1 alt., not selected) | 0.0176 | 361 | 638 | 14 | 14,987 | 13,380 | 836.3 | 0.361 | 0.963 | 0.526 | 0.868 | 0.959 |
| HGB lr=0.05, 63 leaves + n_missing | 0.50 | 290 | 15 | 85 | 15,610 | 42,650 | 2,665.6 | 0.951 | 0.773 | 0.853 | 0.928 | 0.994 |
| **HGB lr=0.05, 63 leaves + n_missing (recommended)** | **0.00048** | **370** | **540** | **5** | **15,085** | **7,900** | **493.8** | 0.407 | 0.987 | 0.576 | 0.928 | 0.966 |
| HGB without n_missing (Q1 alt., not selected) | 0.00054 | 367 | 520 | 8 | 15,105 | 9,200 | 575.0 | 0.414 | 0.979 | 0.582 | 0.927 | 0.967 |

Fitted-training (same final models, 60,000 records): LR at 0.0287 cost 41,120; HGB at 0.00048 cost 19,400 (FN 0,
FP 1,940); HGB at 0.50 cost 0. Cross-validation figures are in `final_results_all_splits.csv`, labelled by split.

**Manager-facing result.** On the 16,000 official test records, the recommended model flagged 910 trucks for APS
inspection, catching **370 of the 375 APS faults and missing 5**, with **540 unnecessary inspections**. Total cost
**7,900** units against **187,500** for flagging nothing (**−179,600, −95.8 %**) and 156,250 for inspecting every
truck (−148,350, −94.9 %). The same model with the default 0.50 threshold would have missed 85 faults (cost 42,650).
For context only, the original description lists the 2016 challenge's best published test score as 9,920
(542 FP, 9 FN); this project evaluated its frozen model once on the same test set, but it is not a like-for-like
competition result.

## 4. Measured answers to the research questions

* **Q1 — missing count.** Model-dependent. For boosting it lowered cross-fitted cost from 36,410 to **35,290 (−1,120)**,
  better in 4 of 5 folds (per-fold changes +670, −380, −180, −840, −390; FN 40 → 36, FP 1,641 → 1,729), so it was
  adopted. For logistic regression it raised cost from 46,030 to **48,720 (+2,690)**, worse in 4 of 5 folds, so it was
  not adopted. On test (reported, not used for choice) the count helped both: HGB 9,200 → 7,900, LR 14,850 → 13,380;
  the LR test result contradicts its CV result, so the LR effect is not consistent. The fold-level boosting gain
  (≈ 2 missed faults over 60,000 records) is small relative to fold variation.
* **Q2 — LR vs boosting.** Histogram gradient boosting gave lower cost: cross-fitted 35,290 vs 46,030 (cheaper in
  **5 of 5 folds**, mean fold saving 2,148, SD 1,255); OOF AP 0.900 vs 0.809; test 7,900 vs 14,850. Consistent with,
  but not proof of, boosting's ability to use non-linear effects, interactions and missingness patterns that a
  linear model on median-imputed, log-scaled inputs cannot represent.
* **Q3 — threshold.** For the same model and scores, the validation-selected threshold (0.00048) instead of 0.50
  raised flagged test records from 305 to 910: 605 additional inspections, made up of 80 additional faults caught
  and 525 additional false alarms. Test cost fell by **34,750 (42,650 → 7,900, −81.5 %)**, i.e. 40,000 saved on
  misses minus 5,250 spent on false alarms. On validation: 1,876 additional inspections = 214 additional faults
  caught + 1,662 additional false alarms (−90,380). **[Revised]**

## 5. Sources actually used

* UCI Machine Learning Repository, *APS Failure at Scania Trucks*, https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks
  (licence CC BY 4.0, DOI 10.24432/C51S51, citation text, donors) — page content retrieved 24 Nov 2026.
* `aps_failure_description.txt` inside the supplied ZIP (Scania CV AB, GPL v3+ notice; class definitions; cost
  matrix; attribute naming; challenge results).
* Software: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1 (`HistGradientBoostingClassifier`,
  `LogisticRegression`, `SimpleImputer`, `StandardScaler`, `StratifiedKFold`, `permutation_importance`,
  `average_precision_score`), matplotlib 3.11.2, nbconvert 7.17.2.

## 7. Figure index (`outputs/figures/`)

| Figure | Supports |
|---|---|
| 01_class_balance_and_missing_per_record | 1.67 % positives; positives miss more measurements per record (1.2, 1.3) |
| 02_missingness_by_predictor | Class-dependent missingness in both directions (1.3) |
| 03_zeros_and_skew | Genuine zeros common; extreme right skew → log1p for LR (1.4, 1.6) |
| 04_validation_cost_vs_threshold | OOF cost against threshold; optimum far below 0.50; shallow minimum (1.7, 1.9) |
| 05_cv_fold_variation | Per-fold cross-fitted cost for all 12 grid settings (1.6) |
| 06_confusion_matrix_recommended_test | Recommended operating point on test, labelled axes (3) |
| 07_test_cost_comparison | Test cost for benchmarks and models (3) |
| 08_permutation_importance | Top 15 predictors by test AP drop — association only (2) |

## 6. Automated checks

* **Automated checks actually executed (all passed):** schema and documented counts; identical column names and
  order; all predictors numeric after parsing; cost values present in the source description; threshold search
  vs brute force on synthetic data; always-negative test check (TN 15,625, FP 0, FN 375, TP 0, cost 187,500);
  every confusion matrix sums to its split size (16,000 or 60,000); TP + FN = 375 for every test row and 1,000 for
  every training/CV row; every cost recomputed as 10 × FP + 500 × FN; cross-fitted cost totals recomputed from
  FN and FP; headline caught + missed = 375; three clean-kernel notebook executions; outputs of successive runs compared
  programmatically and identical; executed notebook contains 0 error outputs; headline figures in this file
  cross-checked against `headline_results.json` and `final_test_comparison.csv` by script.
