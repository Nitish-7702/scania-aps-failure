# Dataset folder

The raw dataset is **not** stored in this repository (it is 56.6 MB, above GitHub's 25 MB browser-upload limit,
and it is published by UCI).

## Where to get it

* **Source:** UCI Machine Learning Repository, *APS Failure at Scania Trucks*
  <https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks>
* **DOI:** [10.24432/C51S51](https://doi.org/10.24432/C51S51)
* **Creator:** Scania CV AB. **Donors:** Tony Lindgren and Jonas Biteus (2016).
* **Licences:** the UCI page lists CC BY 4.0; the files inside the ZIP carry Scania's notice, *Copyright (c) 2016
  Scania CV AB*, under the GNU General Public Licence v3 or later.

## Where to put it

Put the dataset ZIP **here** (`data/`) to run the scripts in `src/` and `python build_notebook.py`. The Colab notebook
(`notebooks/Scania_APS_Colab.ipynb`) also accepts the ZIP beside the notebook, or asks you to upload it in Colab.

The ZIP must contain these three files (it may also be called something like `aps_failure_at_scania_trucks (3).zip`
or `aps+failure+at+scania+trucks.zip`; the notebook recognises it by its contents):

| File inside the ZIP | SHA-256 of the verified copy |
|---|---|
| `aps_failure_training_set.csv` | `bb484302e3a3a1c8ef5e1f0129c4dc7cbd58f350867f95b575461ca21ab6b9da` |
| `aps_failure_test_set.csv` | `2cdf6f7661c7b4c63333c93cdec36a3a82350176b604a2312cf82799fb2712f3` |
| `aps_failure_description.txt` | `57b1eb3c551a678ffc1c8112e5b34c566dd16457642563f58aeb3ca65beeb820` |

The ZIP used for the verified run was named `aps_failure_at_scania_trucks.zip` (56,618,034 bytes, SHA-256
`5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89`). The Python scripts in `src/` expect exactly
that filename in this folder; the Colab notebook accepts any name.

Do not edit or extract the CSV files: the code reads them directly from the ZIP.
