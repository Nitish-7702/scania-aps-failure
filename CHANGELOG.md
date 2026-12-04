# Changelog

## Colab notebook and GitHub packaging — 2 Dec 2026 (`Scania_APS_GitHub_Ready.zip`)

No change to any model, setting, seed, fold, threshold rule, saved prediction or result.

* Added `notebooks/Scania_APS_Colab.ipynb`, built from the new `src/colab_notebook_source.py`
  (`python build_notebook.py colab`). It contains the 26 analysis code cells of `src/aps_analysis.py` unchanged
  and in order (checked programmatically), plus: a "Start here" section; a package/version check; dataset discovery
  that accepts any ZIP filename, a nested ZIP or members in a sub-folder, identified by contents and verified against
  recorded SHA-256 checksums (with a Colab upload prompt if nothing is found); explanatory notes; and a final cell
  that recomputes the results from the current predictions and sets them beside the labelled archived reference.
  Fresh-run outputs go to `outputs/notebook_fresh_run/` (not included in the repository; created when run).
* `build_notebook.py`: new `colab` stage, executed from the `notebooks/` folder.
* Cell 0.0 of the Colab notebook installs the archived package versions in Colab (default; can be switched off)
  after a pre-release check showed that older versions select a different boosting setting. Evidence:
  `outputs/followup/version_sensitivity_check.json`, `version_sensitivity_cv_grid.csv`; `report_evidence.md`
  §2.10 and challenge-log entries 10–11.
* `README.md` rewritten for first-time visitors; `data/README.md` replaces `data/PLACE_DATA_HERE.txt`.

## Final accuracy pass — 24 Nov 2026 (`aps_scania_project_final.zip`)

Scope: wording and labelling corrections only. Selected models, frozen score cut-offs, saved predictions, bootstrap
replicates and the follow-up experiment design are unchanged (the replicate file is byte-identical to the previous
revision). The archive is unchanged and its checksums pass.

| # | File | Original wording or value | Corrected version | Supporting output |
|---|---|---|---|---|
| 1 | `report_evidence.md` §2.11 | "resampled miss counts range from 1 to 10" | "Across 10,000 stratified bootstrap replicates, the model missed between 0 and 14 APS faults. The central 95 % of replicate miss counts lay between 1 and 10. On the actual official test set, the model missed 5 faults." | `outputs/followup/bootstrap_replicates_stratified.csv.gz`; `uncertainty_summary.json` (`hgb_fn_replicate_min_max`, `hgb_fn_central_95pct`) |
| 2 | `src/followup_01_audit_uncertainty.py` → `outputs/followup/uncertainty_table.csv`, `uncertainty_summary.json` | Cost row: "bootstrap 95% range 1-10 misses" (accurate but ambiguous); no miss-count row; key `hgb_fn_ci` | Separate row "Boosting missed APS faults" (5; central 95 % 1–10; replicate range 0–14); keys `hgb_fn_central_95pct`, `hgb_fn_replicate_min_max`, `hgb_fn_observed_on_test`; every row states quantity, units and method (frozen predictions, class counts fixed) | Same files, regenerated |
| 3 | `uncertainty_table.csv`, `report_evidence.md` §2.11, figure F1 | "Cost saving: logistic regression minus boosting"; "Saving vs logistic regression"; "Saving against logistic regression (observed 6,950)" | Named as the saving of selected boosting (score cut-off 0.00048) over selected logistic regression (C = 0.1 log1p, score cut-off 0.0287) on the official test set | `audit_test_reconstruction_full_precision.csv` (14,850 − 7,900 = 6,950) |
| 4 | `report_evidence.md` §1, §2.8, §3 | "0.00048 instead of 0.50 … cost −34,750"; "Threshold 0.00048"; Table 2 caption "net saving 34,750 units" | Named as tuned versus default score cut-off for the same boosting model; "selected score cut-off 0.00048" | `threshold_change_corrected.json` |
| 5 | `report_evidence.md` §2.8 | "The cost rule makes an inspection worthwhile whenever the chance of an APS fault exceeds 10 / (10 + 500) = 1.96 %" | 1.96 % described as a theoretical break-even probability, 10 ÷ (500 + 10), applicable only to a calibrated probability; calibration not established; compared only with the observed 13.2 % fault rate among the 605 additional inspections | `threshold_change_corrected.json` (`break_even_note`, `observed_fault_rate_among_additional_inspections`) |
| 6 | `report_evidence.md` §2.9 | "it memorises training records" | "The model separated the fitted training cases at the default threshold. Its score calibration was not evaluated, and the operating threshold should be revalidated after retraining." | `final_results_all_splits.csv` (fitted-training cost 0 at 0.50) |
| 7 | `technical_evidence.md` §1.6 | "the model memorises training records and its probabilities are not calibrated" | Same precise wording as #6 | As #6 |
| 8 | `technical_evidence.md` §1.7 | "The threshold lies in the extreme low tail of an uncalibrated score" | "The selected value is a model score cut-off in the extreme low tail of the score distribution; score calibration was not evaluated" | `frozen_choices.json` |
| 9 | `src/aps_analysis.py` §3 text (and its notebook) | "Scores are out-of-fold (OOF) probabilities" | "`predict_proba` outputs, treated as model scores (their calibration is not evaluated) … score cut-off" | — (text only; results unchanged) |
| 10 | `src/followup_01_audit_uncertainty.py` §B → `threshold_change_corrected.json` | Break-even field without context | Added `threshold_selected_type` (score cut-off, not a calibrated probability), `break_even_note`, `observed_fault_rate_among_additional_inspections` | Same file |
| 11 | `report_evidence.md` §2.11 | "so on these records boosting's advantage is not a sampling accident" | "none of the 10,000 replicates had a saving ≤ 0 (replicate range 130 to 14,760). This describes resampling variation within this official test set only." | `uncertainty_summary.json` |
| 12 | `report_evidence.md` §2.7 | "mean saving 2,148" | "mean per-fold cross-fitted cost difference 2,148 cost units per 12,000-record fold … not the official-test saving of 6,950" | `q2_model_comparison_folds.csv` |
| 13 | `report_evidence.md` §1, §2.13 | Follow-up result stated without scope | States training-only nested cross-validation, 47,300 → 41,960 (−11.3 %), distinct from Q1 row-level missing count and not an official-test result | `lr_indicator_nested_summary.json` |
| 14 | `report_evidence.md` §2.9 | "(2.13 explains the difference)" | "(2.12 explains the difference)" | — (cross-reference) |
| 15 | `technical_evidence.md` header | Paths `outputs/...` did not exist at that location in the revised project | Note that they refer to `archive/original_run_2026-11-24/outputs/...` (regenerated in `outputs/rerun_original_pipeline/`) | Path check |
| 16 | `README.md` | "archived frozen threshold 0.00048074320353861"; "flag if score ≥ t" | "frozen boosting score cut-off"; "flag if model score ≥ cut-off t (calibration not evaluated)" | — |

Also added: challenge-log entries 7–9 and executed-check notes in `report_evidence.md`.

## Revision — 24 Nov 2026 (follow-up stage, after the official-test result was known)

**Preserved unchanged:** `archive/original_run_2026-11-24/` — the original executed notebook, script, frozen choices,
saved OOF and test scores, official-test results, figures, data dictionary, README and `technical_evidence.md`.
Integrity: `cd archive/original_run_2026-11-24 && sha256sum -c MANIFEST.sha256`.

**Corrected**
* Threshold comparison: the original field `extra_inspections` (and the text "525 more inspections" / "1,662 more
  inspections") held the change in *false positives*. Revised outputs report `flagged_at_0.50`, `flagged_at_selected`,
  `additional_inspections` (605 test; 1,876 validation), `additional_faults_caught` (80; 214) and
  `additional_false_alarms` (525; 1,662). `technical_evidence.md` revised and marked **[Revised]**.
* Description of the original cross-fitted estimate made precise (not fully nested).
* Score files saved at 17 significant digits instead of 6.
* Revised pipeline writes to `outputs/rerun_original_pipeline/` so the archive is never overwritten.

**Added**
* `src/aps_common.py` — shared loader, cost, threshold rule and logistic pipeline for follow-up work.
* `src/followup_01_audit_uncertainty.py` — saved-prediction verification, corrected threshold figures, paired
  class-stratified bootstrap (10,000 replicates), Wilson and Clopper–Pearson intervals.
* `src/followup_02_lr_missing_indicators.py` — nested 5 × 5 training-only experiment.
* `src/followup_03_compare_rerun.py` — fresh refit versus archive.
* `build_notebook.py` now builds and executes all four stages.
* `report_evidence.md` and this changelog.

**Not changed:** methods, grids, seeds, folds, selection rules, frozen models and thresholds, and the official-test
result of record (7,900).
