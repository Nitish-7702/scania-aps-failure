# APS Failure at Scania Trucks — cost-sensitive inspection flagging

Applied machine-learning investigation for a fleet maintenance manager: should a truck record be flagged for an
Air Pressure System (APS) inspection? Success is judged by the dataset's own maintenance cost
(10 units per unnecessary inspection, 500 units per missed APS fault).

## Dataset

* **Source:** UCI Machine Learning Repository, *APS Failure at Scania Trucks*,
  <https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks>
* **DOI:** 10.24432/C51S51
* **Creator:** Scania CV AB. **Donors:** Tony Lindgren and Jonas Biteus. Dataset date September 2016;
  used in the IDA 2016 Industrial Challenge.
* **Licences (two different statements):** UCI lists the dataset under **CC BY 4.0**. The files inside the ZIP
  carry Scania's notice: *Copyright (c) 2016 Scania CV AB*, distributed under the **GNU General Public Licence,
  version 3 or later**. Both should be acknowledged when redistributing or reporting.
* **Citation (UCI):** APS Failure at Scania Trucks [Dataset]. (2016). UCI Machine Learning Repository.
  https://doi.org/10.24432/C51S51

The dataset is **not** included in this project archive. Place the original, unmodified ZIP here:

```
data/aps_failure_at_scania_trucks.zip      # SHA-256 5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89
```

The code reads the CSVs directly from the ZIP; nothing is extracted or edited. Expected members:
`aps_failure_training_set.csv`, `aps_failure_test_set.csv`, `aps_failure_description.txt`.

## How to run

Python 3.11+ (recorded run: Python 3.13.18, Linux, 2 CPU cores, ~7 minutes).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Option A — build and execute the notebook (writes notebooks/aps_analysis.ipynb and all outputs)
python build_notebook.py

# Option B — run the same analysis as a plain script (writes the same outputs, no notebook)
python src/aps_analysis.py
```

Run order: there is a single entry point; either option runs everything top to bottom (schema checks → EDA →
cross-validated experiments → freeze → test evaluation → verification). `src/aps_analysis.py` is the single source
of truth; `build_notebook.py` converts its `# %%` cells into a notebook and executes it in a fresh kernel.

## Project layout

| Path | Contents |
|---|---|
| `src/aps_analysis.py` | Full, commented analysis (cells delimited by `# %%`) |
| `build_notebook.py` | Builds and executes `notebooks/aps_analysis.ipynb` from the script |
| `notebooks/aps_analysis.ipynb` | Executed notebook with all printed results and figures |
| `technical_evidence.md` | Factual decision record for the later formal report |
| `outputs/data_dictionary.csv` | One row per column (171 rows) |
| `outputs/schema_check.json` | File hashes, header line, verified counts |
| `outputs/eda_summary.json`, `outputs/tables/eda_*.csv` | Exploratory findings (training data only) |
| `outputs/tables/cv_fold_assignment.csv` | The fixed 5-fold assignment used by every experiment |
| `outputs/tables/cv_grid_results.csv`, `cv_grid_fold_results.csv` | Settings tested, pooled and per-fold validation results |
| `outputs/tables/q1_*.csv`, `q2_*`, `q3_*` | The three research-question experiments |
| `outputs/frozen_choices.json` | Choices frozen before the test set was used |
| `outputs/tables/final_test_comparison.csv` | Benchmarks and models on the official test set |
| `outputs/tables/final_results_all_splits.csv` | Fitted-training, cross-validation and test results, labelled |
| `outputs/tables/error_analysis_*`, `permutation_importance_test.csv`, `logistic_regression_coefficients.csv` | Error and predictor analysis |
| `outputs/headline_results.json` | Manager-facing headline numbers |
| `outputs/figures/*.png` | Eight figures (see `technical_evidence.md` for what each supports) |
| `outputs/environment.json` | Interpreter and library versions of the run |

## Reproducibility notes

* Seed 42 for the fold split, sub-sampling illustration, boosting and permutation importance.
  Histogram gradient boosting runs a fixed 200 iterations without early stopping, so fits are deterministic.
* The official train/test split is preserved. The test file is used only for schema/count checks until
  `outputs/frozen_choices.json` is written.
* Built-in checks stop the run if: the schema or documented counts differ; the cost values are not found in
  the original description; the threshold search disagrees with a brute-force search; the always-negative test
  check does not give TN 15,625 / FP 0 / FN 375 / TP 0 / cost 187,500; any confusion matrix does not sum to its
  split size; any test row has TP + FN ≠ 375; or any cost does not recompute from FP and FN.
