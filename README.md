# Scania APS failure: which truck records should get an Air Pressure System inspection?

This project uses Scania's anonymised truck data to predict which records involve a failure of the Air Pressure
System (APS), so a workshop can decide which trucks to inspect for that fault. Models are judged by the dataset's
own maintenance cost: 10 units for every unnecessary inspection and 500 units for every missed APS fault.

**▶ Start here: [notebooks/Scania_APS_Colab.ipynb](notebooks/Scania_APS_Colab.ipynb)**. It runs the whole analysis
from the raw data, with explanations, in Google Colab or local Jupyter.

## Run the notebook

The dataset is not stored in this repository. Download the ZIP from the
[UCI page](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) first. It contains
`aps_failure_training_set.csv`, `aps_failure_test_set.csv` and `aps_failure_description.txt`.

**Google Colab**
1. Download [`notebooks/Scania_APS_Colab.ipynb`](notebooks/Scania_APS_Colab.ipynb), open
   <https://colab.research.google.com>, and choose **File → Upload notebook**.
2. **Runtime → Change runtime type → CPU**, then **Runtime → Run all**.
3. The first time, cell 0.0 installs the package versions used for the archived run and stops with a message.
   Choose **Runtime → Restart session**, then **Runtime → Run all** again. (With Colab's own, older versions a
   pre-release check selected a different boosting setting; see
   [version_sensitivity_check.json](outputs/followup/version_sensitivity_check.json).)
4. When the upload button appears (section 0.3), choose the dataset ZIP. Any filename works; the notebook checks
   the contents against recorded SHA-256 checksums.
5. Results are written to `outputs/notebook_fresh_run/` in Colab's file panel; the last cell offers them as a ZIP.
   Save your executed notebook with **File → Download → Download .ipynb**.

**Local Jupyter**
```bash
pip install -r requirements.txt      # add: pip install jupyterlab   (if Jupyter is not installed)
jupyter lab
```
Put the dataset ZIP in [`data/`](data/README.md) or beside the notebook in `notebooks/`, open
`notebooks/Scania_APS_Colab.ipynb`, and run all cells.

## Dataset source and attribution

*APS Failure at Scania Trucks* [Dataset] (2016). UCI Machine Learning Repository.
<https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks>, DOI
[10.24432/C51S51](https://doi.org/10.24432/C51S51). Creator: Scania CV AB; donors: Tony Lindgren and Jonas Biteus.
Licences: UCI lists CC BY 4.0; the files themselves carry *Copyright (c) 2016 Scania CV AB* under the GNU GPL v3
or later. See [data/README.md](data/README.md) for checksums and placement.

## Results

| Where | What |
|---|---|
| [Official-test comparison (archived run of record)](archive/original_run_2026-11-24/outputs/tables/final_test_comparison.csv) | Benchmarks, logistic regression and gradient boosting on the 16,000 official test records |
| [Same comparison, verified fresh refit](outputs/rerun_original_pipeline/tables/final_test_comparison.csv) | Identical results regenerated from the raw data |
| [Uncertainty table](outputs/followup/uncertainty_table.csv) | Bootstrap and binomial intervals on the official test set (frozen predictions) |
| [Training-only follow-up experiment](notebooks/followup_02_lr_missing_indicators.ipynb) ([summary](outputs/followup/lr_indicator_nested_summary.json)) | Nested cross-validation: per-predictor missing-value indicators for logistic regression |
| [report_evidence.md](report_evidence.md) | Every major claim with its evidence, limitation and source file |

Archived official-test result for the recommended model (gradient boosting, 63 leaves, learning rate 0.05, plus a
row-level missing-value count) at its validation-selected **score cut-off 0.00048074320353861**. This is a model
score threshold, not a probability: calibration was not evaluated.

| APS faults caught | APS faults missed | False alarms | Correctly not flagged | Total cost |
|---|---|---|---|---|
| 370 of 375 | 5 | 540 | 15,085 | 7,900 units |

* **Same model, selected cut-off versus default 0.50:** inspections rose from 305 to 910. The 605 additional
  inspections caught 80 more APS faults and produced 525 additional false alarms, saving 34,750 units.
* **Selected boosting versus selected logistic regression (official test):** 7,900 versus 14,850 units, a saving
  of 6,950 units.
* Costs are challenge cost units from the dataset description, not money.

## Folder guide

| Folder or file | Contents |
|---|---|
| [`notebooks/`](notebooks/) | `Scania_APS_Colab.ipynb` (start here) and the four executed project notebooks: `aps_analysis.ipynb` (verified pipeline), `followup_01_audit_uncertainty.ipynb`, `followup_02_lr_missing_indicators.ipynb`, `followup_03_compare_rerun.ipynb` |
| [`src/`](src/) | Documented Python source for every notebook (`colab_notebook_source.py` builds the Colab notebook) |
| [`outputs/`](outputs/) | `rerun_original_pipeline/` (verified refit: tables, figures, saved predictions) and `followup/` (audit, uncertainty, follow-up experiment). Running the Colab notebook adds `notebook_fresh_run/` |
| [`archive/original_run_2026-11-24/`](archive/original_run_2026-11-24/) | The original run of record (code, saved scores, results and figures unchanged), with its `MANIFEST.sha256` checksum file |
| [`data/`](data/README.md) | Where to put the dataset ZIP (not included) |
| [`data_dictionary.csv`](data_dictionary.csv) | One row per column: name, role, type, description |
| [`technical_evidence.md`](technical_evidence.md), [`report_evidence.md`](report_evidence.md), [`CHANGELOG.md`](CHANGELOG.md) | Decision record, evidence pack, and history of corrections |
| [`build_notebook.py`](build_notebook.py), [`requirements.txt`](requirements.txt) | Notebook builder and exact package versions used |

## Reproduce from the command line

From the repository root, with `aps_failure_at_scania_trucks.zip` in `data/` (the scripts expect that exact name):

```bash
pip install -r requirements.txt
python build_notebook.py              # four analysis stages in fresh kernels (~10 minutes on 2 CPU cores)
python build_notebook.py colab        # rebuilds and runs notebooks/Scania_APS_Colab.ipynb (~8 minutes)
```

| Order | Command | Purpose | Writes to |
|---|---|---|---|
| 1 | `python build_notebook.py aps_analysis` | Fresh refit of the verified pipeline from the raw data | `outputs/rerun_original_pipeline/` |
| 2 | `python build_notebook.py followup_01_audit_uncertainty` | Rebuilds the archived test result from saved predictions; bootstrap intervals | `outputs/followup/` |
| 3 | `python build_notebook.py followup_02_lr_missing_indicators` | Nested training-only experiment | `outputs/followup/` |
| 4 | `python build_notebook.py followup_03_compare_rerun` | Compares step 1 with the archive | `outputs/followup/` |

Each stage can also run as a plain script, for example `python src/aps_analysis.py`. To verify the archive's
checksums: `cd archive/original_run_2026-11-24 && sha256sum -c MANIFEST.sha256` (Linux/macOS; on macOS use
`shasum -a 256 -c MANIFEST.sha256`).

**Two different checks.** (1) *Saved-prediction verification* recomputes the archived result from the archived
scores without training anything. (2) *Fresh refit* retrains every model from the raw data. Both reproduced the
archived result in the recorded environment (Python 3.13.18, scikit-learn 1.9.1), and a local Python 3.12 run with
the same package versions did too. With scikit-learn 1.6.1 a different boosting setting was selected (test cost
10,260); the Colab notebook always shows its own results beside the labelled archived reference.

Seeds: 42 (folds, boosting, permutation importance); 20261124 and 20261125 (bootstrap, 10,000 replicates each).

## Limitations in brief

The negative class is trucks with *other* failures, not healthy trucks; predictor names are anonymised, so
influential features have no physical interpretation; records cannot be linked to individual trucks; the 10/500
costs are the challenge's assumptions; and the score cut-off must be revalidated after any retraining. Details are
in [report_evidence.md](report_evidence.md).
