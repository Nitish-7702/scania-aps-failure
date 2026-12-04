# Report evidence pack — APS inspection flagging (Scania trucks)

Purpose: the factual material for a later 3,000-word technical report for a fleet maintenance manager. It is not the
report. British English. Costs are challenge cost units (10 per unnecessary inspection, 500 per missed APS fault),
not currency.

**Final accuracy pass (24 Nov 2026).** This version corrects the bootstrap miss-count wording, separates the model
score cut-off from the theoretical break-even probability, removes unsupported calibration language, and names the
comparator for every saving. Each correction is listed in `CHANGELOG.md`. Selected models, frozen cut-offs,
predictions and the experiment design are unchanged.

**Stage labels used below.** **[O]** = original investigation (`archive/original_run_2026-11-24/`, choices frozen
before the single official-test evaluation). **[F1]** audit and uncertainty, **[F2]** logistic missing-indicator
experiment, **[F3]** fresh refit comparison — all follow-up work done on 24 Nov 2026 *after* the test result was
known; none of it chose a model, threshold or feature from the test set. Paths are relative to the project root;
"O-nb §" means a heading in `archive/original_run_2026-11-24/notebooks/aps_analysis.ipynb` (identical content in
`notebooks/aps_analysis.ipynb`).

---

## 1. Argument outline for the report

| Report step | Research question | One-line finding | Evidence below |
|---|---|---|---|
| The problem and the data | — | Records of trucks *with a failure*; `pos` = APS component failure; heavy imbalance and missingness | 2.1–2.5 |
| Does a missing-measurement count help? | **Q1** | Helped boosting slightly (−1,120 cross-fitted, 4/5 folds); hurt logistic regression (+2,690, 4/5 folds worse) | 2.6 |
| Which model? | **Q2** | Boosting cheaper than selected logistic regression in 5/5 cross-validation folds and on the official test set (7,900 vs 14,850, a saving of 6,950 for boosting versus selected logistic regression); paired class-stratified bootstrap central 95 % interval for that saving 3,180–11,150 cost units | 2.7, 2.11 |
| Which threshold? | **Q3** | Same boosting model, score cut-off 0.00048 instead of the default 0.50: 605 additional inspections (80 additional APS faults caught + 525 additional false alarms), saving 34,750 cost units for the tuned versus the default cut-off | 2.8 |
| How reliable is it? | Q2/Q3 | Training fit is over-optimistic; test result verified from saved scores and by fresh refit; boosting official-test cost 7,900 with paired class-stratified bootstrap central 95 % interval 5,940–10,310 cost units | 2.9–2.12 |
| Could the weaker model be improved? | Follow-up to Q1/Q2 | Per-predictor missing-value indicators cut logistic-regression cost from 47,300 to 41,960 (−11.3 %) in training-only nested cross-validation, better in 4/5 folds; not an official-test result and distinct from the Q1 row-level missing count | 2.13 |

---

## 2. Evidence by question or decision

Each entry: **Question/constraint · Evidence · Options (tested vs considered) · Method and why · Result and meaning ·
Limitation · Source.**

### 2.1 Dataset suitability [O]
* **Question:** Can this dataset support an inspection-flagging decision?
* **Evidence:** 60,000 training records (1,000 `pos`) and 16,000 test records (375 `pos`), 170 anonymised predictors,
  official split preserved; header on line 21 after a GPL notice; schema, counts and column order verified in code.
* **Options:** Hard-coded header offset (considered) vs searching for the `class,` line (tested and used).
* **Method/why:** Read the ZIP in place, parse only `na` as missing, assert every documented count, so any change to
  the source stops the run.
* **Result/meaning:** All checks passed; the data are internally consistent with the documentation.
* **Limitation:** Population is *trucks that had a failure*, selected by experts; no time window, no truck identifier,
  no information on whether readings precede the failure. Suitable for "which failing truck should get an APS
  check", not for predicting when a healthy truck will fail.
* **Source:** O-nb §1; `outputs/rerun_original_pipeline/schema_check.json`.

### 2.2 Target meaning [O]
* **Evidence:** Source description: `pos` = failures of a specific APS component; `neg` = failures of components not
  related to the APS. Cost_1 = 10 (unnecessary check), Cost_2 = 500 (missed faulty truck), asserted against the text.
* **Method/why:** `pos` treated as the positive class; total cost is the primary metric because it is the problem
  owner's stated loss.
* **Limitation:** `neg` is not "healthy"; performance on a general fleet with healthy trucks is unknown.
* **Source:** O-nb §1 (task definition); `aps_failure_description.txt`.

### 2.3 Anonymisation [O]
* **Evidence:** All predictor names are masked (`aa_000` … `eg_000`); seven identifiers have ten bins each, consistent
  with the documented seven histograms (inferred from naming only); two irregular names (`am_0`, `ec_00`).
* **Why it limits interpretation:** Without the physical quantity, unit or bin boundaries, an influential predictor
  cannot be linked to a component, sensor or operating condition; extreme values cannot be checked against
  engineering limits; and domain knowledge cannot be used to argue that patterns will transfer to other fleets.
  Importance results (top: `ay_008`, `aa_000`, `bj_000`; test AP drop 0.013, 0.012, 0.011) are statistical
  associations in this dataset only.
* **Source:** `outputs/rerun_original_pipeline/data_dictionary.csv`; O-nb §5 (influential predictors); figure 08.

### 2.4 Class imbalance [O]
* **Evidence:** 1.67 % positive in training, 2.34 % in test. A 5,000-row sample would keep ~83 positives
  (seeded draw: 95); full 5-fold CV keeps 200 positives per validation fold. Flagging nothing scores 97.7 % test
  accuracy at cost 187,500.
* **Options:** Sub-sampling (considered, rejected); class weights, undersampling, SMOTE (considered, **not tested**);
  cost-based threshold on all data (tested, used).
* **Method/why:** All 60,000 records (full grid ran in ~7 min); imbalance handled by choosing the threshold that
  minimises 10·FP + 500·FN, which acts directly on the 50:1 cost ratio.
* **Limitation:** No measured evidence on resampling or weighting.
* **Source:** O-nb §2; `outputs/rerun_original_pipeline/tables/eda_subsample_positives.csv`.

### 2.5 Missingness [O, F2]
* **Evidence:** 8.33 % of cells missing; only **591 of 60,000** training rows complete (76 `pos`). Positives miss more
  measurements (median 20.5 vs 8). Direction differs by predictor: in `bm_000`–`br_000`, 67–83 % of negatives but
  only 7–9 % of positives are missing; elsewhere positives are missing more often. `cd_000` has one observed value
  but its missingness is class-associated (6.4 % vs 1.6 % positive rate).
* **Options:** Complete-case deletion (evaluated by count only, rejected); dropping sparse predictors (rejected —
  missingness is predictive); median imputation inside folds for logistic regression (tested); native NaN handling in
  boosting (tested); row-level missing count (tested, Q1); per-predictor indicators for logistic regression
  (**tested in F2**).
* **Source:** O-nb §2; `outputs/rerun_original_pipeline/tables/eda_missing_*.csv`, `eda_complete_case_scenarios.csv`;
  figures 01–02.

### 2.6 Q1 — row-level missing count [O]
* **Method:** Same configuration, same folds and threshold rule, with and without `n_missing` (computed before
  imputation, no fitted parameters). Adoption rule fixed before running: lower cross-fitted cost and not worse in
  ≥ 3 folds.
* **Result:** Boosting 36,410 → **35,290 (−1,120)**, better in 4/5 folds (FN 40 → 36, FP 1,641 → 1,729) → adopted.
  Logistic 46,030 → **48,720 (+2,690)**, worse in 4/5 → not adopted. Test (reported only, not used for choice):
  boosting 9,200 → 7,900; logistic 14,850 → 13,380, contradicting its CV result.
* **Meaning:** Small, model-dependent effect; for boosting roughly two fewer missed faults per 60,000 records.
* **Limitation:** Gain is within fold-to-fold variation; the logistic result is inconsistent between CV and test.
* **Source:** O-nb "Q1"; `outputs/rerun_original_pipeline/tables/q1_missing_count_experiment.csv`.

### 2.7 Feature selection and algorithm choice — Q2 [O]
* **Feature policy:** All 169 predictors with varying values kept; only `cd_000` dropped. Near-constant predictors
  kept because rare non-zero values are informative (e.g. `ag_000`: 97 of 196 non-zero records positive). No
  data-derived filter (considered, **not tested**) — avoids refitting a filter inside folds. 178 predictor pairs have
  rank correlation > 0.95.
* **Grid tested:** Logistic (raw vs log1p × C 0.01/0.1/1) and boosting (learning rate 0.05/0.1 × 15/31/63 leaves,
  200 iterations), same 5 folds. Selection: lowest cross-fitted cost.
* **Result:** Best logistic C = 0.1 log1p, 46,030; best boosting lr 0.05 / 63 leaves, 36,410 (35,290 with count).
  Boosting cheaper than logistic regression in **5 of 5 folds** (mean per-fold cross-fitted cost difference 2,148 cost
  units per 12,000-record fold, SD 1,255; not the official-test saving of 6,950). log1p helped logistic at every C.
* **Meaning:** The flexible tree model, which handles skew, interactions and missing values natively, gave
  consistently lower cost; consistent with but not proof of those mechanisms.
* **Limitation:** Small grids; best boosting setting at the grid edge; one unstable setting (lr 0.1 / 15 leaves:
  fold AP 0.60 and 0.68); hyper-parameters selected on the same cross-fitted results they are reported with.
* **Source:** O-nb §3 and "Q2"; `tables/cv_grid_results.csv`, `cv_grid_fold_results.csv`; figure 05.

### 2.8 Threshold selection — Q3 [O, corrected in F1]
* **Method:** Exhaustive search over out-of-fold model scores for the score cut-off minimising 10·FP + 500·FN; flag
  if score ≥ cut-off; ties → fewer missed faults → higher cut-off. The selected boosting value 0.00048074320353861 is
  a **validation-selected model score cut-off**, not a probability; score calibration was not evaluated.
* **Corrected test result (same model, same scores):**

  | | Flagged | APS faults caught | Missed | False alarms | Cost |
  |---|---|---|---|---|---|
  | Default score cut-off 0.50 | 305 | 290 | 85 | 15 | 42,650 |
  | Selected score cut-off 0.00048 | 910 | 370 | 5 | 540 | 7,900 |
  | **Change (selected − default, same boosting model)** | **+605 additional inspections** | **+80** | −80 | **+525 additional false alarms** | **−34,750** |

  Check: 80 × 500 = 40,000 saved on misses; 525 × 10 = 5,250 spent on false alarms; 40,000 − 5,250 = 34,750.
  Validation (pooled out-of-fold, 60,000 records): flagged 823 → 2,699 = 1,876 additional inspections
  (214 additional faults caught + 1,662 additional false alarms), cost −90,380.
* **Correction:** the original files labelled the false-alarm increase (525; 1,662 on validation) as "extra
  inspections". The archive is left unchanged; the revised outputs and `technical_evidence.md` use the correct terms.
* **Workshop terms:** 910 of 16,000 records flagged = **5.7 %** inspected (1.9 % at 0.50). Of the 910 alerts,
  **370 (40.7 %) were genuine APS faults**; about 2.5 inspections per fault found. Separately from the score cut-off,
  the challenge costs imply a **theoretical break-even probability** of 10 ÷ (500 + 10) = **1.96 %**: if the
  probability of an APS fault were known and calibrated, an inspection would lower expected cost whenever it
  exceeded 1.96 %. This project did not establish calibration, so 1.96 % is not compared with the score cut-off.
  It can be compared with an observed rate: on the official test set the 605 additional inspections found an APS
  fault 13.2 % of the time (80 / 605), above 1.96 %, which is why the lower cut-off reduced challenge cost
  (80 × 500 = 40,000 saved; 525 × 10 = 5,250 spent). Under the published costs, lower precision is therefore
  rational.
* **Unknowns the dataset cannot settle:** whether the workshop has capacity for 5.7 % of records (≈ 3 × the 0.50
  workload); real labour, parts and downtime costs; whether a missed APS fault really costs 50 times an inspection;
  whether an inspection reliably finds the fault; and whether prevalence (2.34 % in test) matches the fleet.
* **Source:** `outputs/followup/threshold_change_corrected.json`; O-nb "Q3"; figure 04; F1 notebook §B.

### 2.9 Fitted-training versus validation performance [O]
| Model (frozen threshold) | Fitted training (60,000) | Pooled OOF (optimistic) | Cross-fitted OOF | Official test (16,000) |
|---|---|---|---|---|
| Boosting | 19,400 (FN 0) · 323 per 1,000 | 34,330 · 572 | 35,290 · 588 | 7,900 · 494 |
| Logistic | 41,120 · 685 | 45,200 · 753 | 46,030 · 767 | 14,850 · 928 |

* **Meaning:** The model separated the fitted training cases at the default threshold (training cost 0 at 0.50). Its
  score calibration was not evaluated, and the operating threshold should be revalidated after retraining. Fitted
  training results are therefore not used to judge it; out-of-fold and official-test estimates are the credible
  ones. The cross-fitted estimate is not fully nested (2.12 explains the difference).
* **Source:** `outputs/rerun_original_pipeline/tables/final_results_all_splits.csv`, `cv_grid_results.csv`.

### 2.10 Official-test performance and its verification [O, F1, F3]
* **Result of record (archive):** boosting 370 caught, 5 missed, 540 unnecessary inspections, cost **7,900**;
  logistic 14,850; flag nothing 187,500; flag all 156,250. Recall 98.7 %, precision 40.7 %, AP 0.928.
* **Saved-prediction verification [F1]:** Recomputed from archived scores and the original test CSV labels: labels
  identical row by row; `pos` = 1; rule ≥; all confusion matrices sum to 16,000 with TP + FN = 375; every cost equals
  10·FP + 500·FN; all six archived model rows and both benchmarks reproduced exactly. Archived scores were stored at
  6 significant figures: no test score lies within rounding distance of any threshold (closest relative gap 1.0 × 10⁻⁴
  vs rounding error ≤ 5 × 10⁻⁶), and `≥` and `>` give identical decisions; rounding changes average precision by at
  most 3.4 × 10⁻⁶. Frozen thresholds recomputed from archived out-of-fold scores give the same costs (34,330; 45,200).
* **Fresh refit [F3]:** Re-executing the whole original pipeline from the raw ZIP in a fresh kernel reproduced every
  selected configuration, the boosting score cut-off 0.00048074320353861 and logistic score cut-off 0.02866428190689109
  exactly, the full CV grid and every test count (7,900). Score differences versus the archive were ≤ 5.0 × 10⁻⁶
  relative, i.e. only the archive's 6-figure rounding.
* **Limitation:** The refit ran in the same software environment (Python 3.13.18, scikit-learn 1.9.1, 2 cores) as
  the original, so on its own it shows determinism, not portability.
* **Portability check (added 2 Dec 2026, before releasing the Colab notebook):** two further local runs of
  `notebooks/Scania_APS_Colab.ipynb` in Python 3.12 virtual environments (not a Google-hosted Colab runtime).
  With the archived package versions, every choice and result matched the archive (validation grid identical; 7,900).
  With older versions (scikit-learn 1.6.1, pandas 2.2.2, numpy 2.0.2) the selected logistic regression and its
  test cost (14,850) were unchanged, but the boosting validation costs differed, a different boosting setting was
  selected (learning rate 0.1 instead of 0.05) and its official-test cost was 10,260 (364 caught, 11 missed, 476
  false alarms). Boosting remained cheaper than selected logistic regression. **Meaning:** the *choice between
  boosting settings* depends on the library version because their validation costs are close; the conclusion that
  boosting beats logistic regression held in both environments. The archived run remains the result of record, and
  the Colab notebook installs the archived versions by default.
  Source: `outputs/followup/version_sensitivity_check.json`, `outputs/followup/version_sensitivity_cv_grid.csv`.
* **Source:** `outputs/followup/audit_summary.json`, `audit_test_reconstruction_full_precision.csv`,
  `audit_threshold_precision_check.csv`, `audit_average_precision_rounding.csv`, `rerun_vs_archive.json`.

### 2.11 Uncertainty [F1]
All quantities refer to the official test set (16,000 records, 375 APS faults) and the frozen predictions and score
cut-offs.

| Quantity | Estimate | 95 % interval | Units | Method |
|---|---|---|---|---|
| Boosting total challenge cost | 7,900 | 5,940 – 10,310 | challenge cost units | paired class-stratified bootstrap, central 95 % of 10,000 replicates |
| Boosting missed APS faults | 5 | 1 – 10 (replicate range 0 – 14) | faults missed of 375 | paired class-stratified bootstrap, central 95 % of 10,000 replicates |
| Boosting APS recall | 98.7 % (370/375) | 96.9 % – 99.4 % | share of the 375 faults flagged | Wilson score interval (Clopper–Pearson exact: 96.9 – 99.6 %) |
| Saving of boosting versus selected logistic regression (logistic cost 14,850 minus boosting cost 7,900) | 6,950 | 3,180 – 11,150 | challenge cost units | paired class-stratified bootstrap, central 95 % of 10,000 replicates |

* **Method:** 10,000 replicates, seed 20261124. Stratified by true class: each replicate redraws 375 faults from the
  375 and 15,625 non-faults from the 15,625, so the observed class counts (and therefore the 2.34 % prevalence) are
  held fixed. The bootstrap uses the frozen test predictions and frozen score cut-offs; no model is refitted. Paired:
  both models are scored on the same redrawn records. Unstratified sensitivity (class counts allowed to vary,
  seed 20261125): boosting cost 5,890 – 10,380; saving of boosting versus selected logistic regression
  3,130 – 11,280 (1 of 10,000 replicates ≤ 0).
* **Meaning for the manager:** The cost interval is wide because it rests on only 5 missed faults, each worth 500
  units. Across 10,000 stratified bootstrap replicates, the model missed between 0 and 14 APS faults. The central
  95 % of replicate miss counts lay between 1 and 10. On the actual official test set, the model missed 5 faults.
  The central 95 % of replicate costs lay between 5,940 and 10,310 cost units. The interval for the saving of
  boosting versus selected logistic regression **does not cross zero**: none of the 10,000 replicates had a saving
  ≤ 0 (replicate range 130 to 14,760). This describes resampling variation within this official test set only.
* **What the intervals do not capture:** retraining variability (a new fit, threshold or seed); dependence between
  records from the same truck (no identifiers, so the effective sample may be smaller and intervals too narrow);
  a change of fleet, prevalence, season or truck model; and any error in the cost figures themselves.
* **Source:** `outputs/followup/uncertainty_table.csv`, `uncertainty_summary.json`, figure F1.

### 2.12 How the original validation compares with the nested follow-up
* **Original cross-fitted procedure [O]:** one set of out-of-fold scores; for fold *k*, threshold chosen on the
  pooled scores of the other four folds and applied to fold *k*. Fold *k*'s records never chose its own threshold,
  but fold *k*'s labels helped train the models whose scores chose it.
* **Nested procedure [F2]:** for each outer fold, inner 5-fold out-of-fold scores *within the outer training data*
  choose the threshold; the model is refitted on the outer training data and applied once to the untouched outer
  fold. Nothing from the outer fold touches fitting or threshold choice.

### 2.13 Follow-up experiment — per-predictor missing indicators for logistic regression [F2]
* **Question:** Does adding one binary missing-value indicator per eligible predictor lower cost relative to median
  imputation alone?
* **Design:** Training file only. Baseline = original selected logistic pipeline (log1p, median imputation,
  standardisation, C = 0.1, 169 predictors, no missing count). Experimental = same plus indicators. Identical outer
  folds (verified equal to the original assignment), inner folds, seed 42, cost function and threshold rule.
  Eligibility: a predictor gets an indicator if it has ≥ 1 missing value in the fitting partition — 168 of 169 in
  every outer fit (`aa_000` is never missing). A predictor complete during fitting gets no indicator; if it is
  missing later, it is median-filled silently with no indicator (demonstrated in the notebook). Decision rule fixed
  in the script before running: keep indicators only if total nested cost falls and ≥ 3 of 5 folds improve.
  This experiment is distinct from Q1, which added a single row-level missing-count feature, and it produces no
  official-test result.
* **Result:**

  | Training-only nested CV (60,000 records, 5 outer folds) | Total nested cost | Missed faults | False alarms | Inspections | Mean outer AP |
  |---|---|---|---|---|---|
  | Baseline | 47,300 | 48 | 2,330 | 3,282 | 0.808 |
  | Indicators | 41,960 | 46 | 1,896 | 2,850 | 0.828 |
  | Change | **−5,340 (−11.3 %)** | −2 | −434 | −432 | +0.020 |

  Per-fold differences (indicators − baseline): +310, −2,290, −1,130, −1,150, −1,080 → **4 of 5 folds improved**
  (mean −1,068, SD 922). No convergence warnings.
* **Meaning:** Supports keeping indicators *for logistic regression*. The gain comes mainly from fewer unnecessary
  inspections (−434) rather than fewer missed faults (−2), i.e. the indicators sharpen the ranking (AP up in all 5
  folds) so the chosen threshold flags fewer non-faults.
* **Limitation / scope:** Two logistic pipelines only. Boosting was not evaluated under this nested protocol, so this
  experiment says nothing about whether improved logistic regression would match boosting (boosting's original
  cross-fitted 35,290 is on a different protocol and is not comparable). Five folds give no formal significance
  test; one fold got worse. The official test set was not used.
* **Source:** `outputs/followup/lr_indicator_nested_summary.json`, `lr_indicator_nested_paired.csv`,
  `lr_indicator_nested_folds.csv`, `lr_indicator_nested_outer_scores.csv.gz`; `notebooks/followup_02_lr_missing_indicators.ipynb`.

---

## 3. Recommended main-body figures and tables (maximum four)

| # | Item | Proposed caption | Decision it helps the reader understand |
|---|---|---|---|
| 1 | Table: official-test comparison (benchmarks, logistic and boosting at 0.50 and at the selected threshold) — from `outputs/rerun_original_pipeline/tables/final_test_comparison.csv` (or archive figure 07) | *Table 1. Official test set (16,000 records, 375 APS faults): inspections, faults caught and missed, and challenge cost for each approach. Thresholds were fixed on training data before this evaluation.* | Which flagging approach to adopt, judged against "inspect nobody" and "inspect everybody". |
| 2 | Figure: validation cost versus score cut-off (`outputs/rerun_original_pipeline/figures/04_validation_cost_vs_threshold.png`) | *Figure 1. Out-of-fold challenge cost on 60,000 training records against the model score cut-off (log scale). The cost-minimising cut-offs lie far below the default 0.50; the scores are not shown to be calibrated probabilities.* | Why the alert cut-off is set so low, and that cost changes slowly near the optimum. |
| 3 | Table: corrected default-vs-selected score cut-off breakdown (section 2.8 table) | *Table 2. Same boosting model, official test set: moving from the default cut-off 0.50 to the selected score cut-off 0.00048 raised inspections from 305 to 910. The 605 additional inspections comprised 80 additional APS faults caught and 525 additional false alarms; saving of the tuned versus the default cut-off 34,750 cost units.* | What the workshop gains and pays for the lower threshold, in inspection workload terms. |
| 4 | Table: uncertainty (section 2.11 table; rows of `outputs/followup/uncertainty_table.csv` for total cost, missed faults, Wilson recall and the saving versus selected logistic regression) | *Table 3. Official test set, frozen predictions: 95 % intervals for boosting total cost, missed faults, APS recall and the saving of boosting versus selected logistic regression (paired class-stratified bootstrap, 10,000 replicates, observed class counts held fixed; Wilson interval for recall).* | How much confidence to place in the result and in boosting's advantage. |

**Appendix material:** full data dictionary (`data_dictionary.csv`); EDA tables and figures 01–03 (class balance,
missingness, zeros and skew); hyper-parameter grid and per-fold results (`cv_grid_results.csv`,
`cv_grid_fold_results.csv`, figure 05); Q1 tables; confusion matrix (figure 06); threshold sensitivity
(`threshold_sensitivity_recommended.csv`); error analysis and permutation importance (figure 08); logistic
coefficients; bootstrap histograms (figure F1); follow-up per-fold table; saved-prediction audit and refit
comparison; `technical_evidence.md`.

---

## 4. Technical challenge log (documented events only)

| # | Stage | Issue | How detected | Correction | How verified |
|---|---|---|---|---|---|
| 1 | O | First missingness chart (figure 02) title said positives are missing more often in the sparsest predictors; the data show the opposite for `bm_000`–`br_000` | Visual inspection of the rendered figure against `eda_missing_by_predictor.csv` | Title rewritten to "differs sharply by class, in both directions"; a first replacement annotation that also grouped `ab_000` and `cr_000` with them was itself checked against the table (they are equally missing in both classes) and corrected before re-execution | Notebook re-executed in a fresh kernel; figure inspected; tables unchanged (programmatic comparison) |
| 2 | O | First threshold plot (figure 04) used a grid starting at 0.001, so it did not show the boosting optimum (0.00048) and labelled it "t=0.000" | Visual inspection | Log-spaced grid 10⁻⁵ to 0.999; labels to 2 significant figures | Re-executed; optimum visible at 0.00048, cost 34,330 |
| 3 | O → F1 | Threshold comparison labelled the change in false positives (525 test; 1,662 validation) as "extra inspections"; additional inspections were 605 and 1,876 | Follow-up audit of field definitions in code against recomputed flag counts | New fields `flagged_at_0.50`, `flagged_at_selected`, `additional_inspections`, `additional_faults_caught`, `additional_false_alarms` in the revised pipeline and F1; `technical_evidence.md` revised; archive left unchanged | Assertions in code: 605 = 80 + 525 and 34,750 = 80·500 − 525·10; fresh refit reproduces the corrected fields |
| 4 | F1 | Archived scores stored to 6 significant figures, which could in principle flip decisions near a threshold and changes tie structure | Reading the saved CSVs; average precision recomputed from them differed from archived values by up to 3.4 × 10⁻⁶ | Revised pipeline and follow-up save scores to 17 significant digits; AP difference recorded, not hidden | No score within rounding distance of any threshold; all confusion counts reproduced exactly; refit scores differ from archive by ≤ 5 × 10⁻⁶ relative |
| 5 | F1 | Original wording "the threshold is never tuned on the records it is scored on" was correct but implied a fully independent estimate | Review while designing the nested experiment | Wording made precise in revised script and evidence; nested design used for F2 | Text check; nested procedure implemented and run |
| 6 | O | Boosting with learning rate 0.1 and 15 leaves was unstable (fold AP 0.60 and 0.68 vs ≈ 0.89 elsewhere) | Per-fold results table | Not a code fault; recorded as a finding; that setting was not selected by the rule | `cv_grid_fold_results.csv` reproduced by fresh refit |
| 7 | F1 → final pass | `report_evidence.md` (and the follow-up handover) described the bootstrap miss counts as ranging "from 1 to 10"; 1–10 is the central 95 % interval, while the replicate minimum and maximum are 0 and 14 | Review requested by the author; recalculated from `bootstrap_replicates_stratified.csv.gz` | Wording corrected; the uncertainty code now reports replicate minimum/maximum separately from the central 95 % interval and adds a miss-count row | Code asserts min 0, max 14, central 95 % 1–10; replicate file byte-identical before and after |
| 8 | O/F1 → final pass | Files stated that the model "memorises training records" and that its scores are "not calibrated" / "uncalibrated", and presented 1.96 % as "the chance of an APS fault" without the calibration assumption; no calibration analysis exists in the project | Review requested by the author; search of all revised files | Replaced with: the model separated the fitted training cases at the default threshold; score calibration was not evaluated; operating threshold to be revalidated after retraining. 0.00048 described as a score cut-off; 1.96 % described as a theoretical break-even for calibrated probabilities | Text search of revised files for these terms; archive left unchanged and checksums pass |
| 9 | F2 write-up → final pass | Section 2.9 pointed to "2.13" for the nested-versus-cross-fitted explanation, which is in 2.12 | Cross-reference check | Reference corrected | Text check |
| 10 | Colab release | A run with older, Colab-style package versions selected a different boosting setting and gave a test cost of 10,260 instead of 7,900 | Pre-release test run of the Colab notebook in a Python 3.12 environment with scikit-learn 1.6.1 | Nothing in the analysis changed; the notebook gained cell 0.0, which in Colab installs the archived package versions and asks for a session restart (can be switched off), and its final cell always shows fresh results beside the labelled archived reference | Second test run on Python 3.12 with the archived versions reproduced the archive exactly; recorded in `version_sensitivity_check.json` |
| 11 | Colab release | The first version of cell 0.0 crashed outside Colab when no `google` package was installed (`ModuleNotFoundError` from the Colab check) | Branch tests of cell 0.0 (local old versions, local archived versions, simulated Colab install-and-restart, opt-out) | Check wrapped so a missing `google` package means "not Colab" | All four branches re-tested and behaved as intended |

No convergence warnings occurred in any logistic fit (original or follow-up).

---

## 5. Executed checks
* Executed in this follow-up: archive integrity (`sha256sum -c MANIFEST.sha256`); saved-prediction reconstruction
  with the assertions listed in 2.10; corrected threshold assertions; bootstrap (10,000 × 2); nested experiment
  with per-fold confusion checks (TP + FN = 200, sums 12,000, cost formula); all four stages executed in fresh
  kernels via `python build_notebook.py` (0 error outputs); follow-up outputs from the notebook run identical to an
  earlier script run; fresh refit compared with the archive (identical choices, thresholds and counts).
* Executed in the final accuracy pass: bootstrap miss counts recalculated from the saved replicate file (min 0,
  max 14, central 95 % 1–10) with assertions in code; headline claims rechecked against saved outputs (370/5/540/
  15,085/7,900; 305 → 910 = 80 + 525; 34,750; 14,850 − 7,900 = 6,950; 47,300 → 41,960 = −11.3 %); all four stages
  re-executed in fresh kernels; outputs compared with the previous revision; archive checksums verified; file paths
  in `README.md` and this file checked for existence; final ZIP test-extracted.
