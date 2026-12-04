# %% [markdown]
# # APS Failure at Scania Trucks — cost-sensitive inspection flagging
#
# **Audience:** a fleet maintenance manager deciding whether a truck record should be flagged for an
# Air Pressure System (APS) inspection.
#
# **What this notebook does, in order**
# 1. Reads the original ZIP (unchanged), locates the CSV header after the licence text, parses `na` as missing,
#    and verifies the documented schema and counts.
# 2. Explores the *training* data only and records the implications of each finding.
# 3. Runs controlled, cross-validated experiments for three questions (missing-count feature, model family,
#    inspection threshold) on fixed, shared folds.
# 4. Freezes every choice, refits on the full training set, and evaluates once on the official test set.
#
# **Revision note (follow-up stage, 24 Nov 2026).** This is the revised copy of the original analysis. The method,
# grids, seeds, folds and selection rules are unchanged. Changes: (1) outputs go to `outputs/rerun_original_pipeline/`
# so the archived original in `archive/original_run_2026-11-24/` is never overwritten; (2) the threshold comparison
# now reports additional *inspections* (flagged records) separately from additional *false alarms* — the original
# field `extra_inspections` actually held the change in false positives; (3) scores are saved with 17 significant
# digits instead of 6; (4) the description of the cross-fitted estimate is made more precise.
# Spelling: British English.

# %%
# ---- Configuration -----------------------------------------------------------------------------------------
import hashlib
import io
import json
import os
import platform
import time
import warnings
import zipfile
from pathlib import Path

import matplotlib
try:  # inside Jupyter: keep the inline backend so figures display in the notebook
    get_ipython()  # noqa: F821
except NameError:  # plain script: headless rendering, figures are only saved to disk
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore", message=".*non-interactive.*")  # plt.show() under Agg in script mode

# Project root = parent of src/ when run as a script; current dir's parent when run as a notebook in src/.
try:
    ROOT = Path(__file__).resolve().parent.parent
except NameError:
    ROOT = Path.cwd().resolve()
    if ROOT.name == "src":
        ROOT = ROOT.parent

DATA_ZIP = ROOT / "data" / "aps_failure_at_scania_trucks.zip"
OUT = ROOT / "outputs" / "rerun_original_pipeline"
FIG = OUT / "figures"
TAB = OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
COST_FP = 10    # unnecessary inspection (Cost_1 in the Scania description)
COST_FN = 500   # missed APS fault (Cost_2 in the Scania description)
DEFAULT_THRESHOLD = 0.50

EXPECTED = {
    "train_rows": 60000, "train_pos": 1000,
    "test_rows": 16000, "test_pos": 375,
    "n_columns": 171, "n_predictors": 170,
}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
# Reference categorical palette (fixed order) + neutral grey
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8985"

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

print("Python", platform.python_version(), "| pandas", pd.__version__, "| numpy", np.__version__,
      "| scikit-learn", sklearn.__version__, "| matplotlib", matplotlib.__version__)
print("Project root:", ROOT)

# %% [markdown]
# ## 1. Verify the data and define the task
#
# The ZIP is read in place with `zipfile`; nothing is extracted or edited. Each CSV begins with a GPL licence
# notice; the header row is located by searching for the first line that starts with `class,` rather than by
# hard-coding a line number. `na` is the only missing-value token (`keep_default_na=False` stops pandas from
# also treating strings such as `NA` or empty strings as missing), so genuine zeros remain zeros.

# %%
assert DATA_ZIP.exists(), f"Place the original ZIP at {DATA_ZIP}"
zip_sha256 = hashlib.sha256(DATA_ZIP.read_bytes()).hexdigest()

def read_member(zf, name):
    raw = zf.read(name)
    text = raw.decode("latin-1")  # the description contains Latin-1 characters (Södertälje)
    return raw, text

with zipfile.ZipFile(DATA_ZIP) as zf:
    members = zf.namelist()
    print("ZIP members:", members)
    _, description = read_member(zf, "aps_failure_description.txt")
    frames, provenance = {}, {}
    for split, name in [("train", "aps_failure_training_set.csv"), ("test", "aps_failure_test_set.csv")]:
        raw, text = read_member(zf, name)
        lines = text.splitlines()
        header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("class,"))
        df = pd.read_csv(io.StringIO(text), skiprows=header_idx, na_values=["na"], keep_default_na=False)
        frames[split] = df
        provenance[split] = {"member": name, "sha256": hashlib.sha256(raw).hexdigest(),
                             "header_line_number_1based": header_idx + 1,
                             "preamble_lines_skipped": header_idx}
train_raw, test_raw = frames["train"], frames["test"]

# --- Schema verification (test file: integrity, schema and documented counts only) ---
checks = {
    "train_rows": len(train_raw), "train_pos": int((train_raw["class"] == "pos").sum()),
    "test_rows": len(test_raw), "test_pos": int((test_raw["class"] == "pos").sum()),
    "n_columns": train_raw.shape[1], "n_predictors": train_raw.shape[1] - 1,
}
for k, v in EXPECTED.items():
    assert checks[k] == v, f"Schema discrepancy for {k}: expected {v}, found {checks[k]}"
assert test_raw.shape[1] == EXPECTED["n_columns"]
assert list(train_raw.columns) == list(test_raw.columns), "Column names/order differ between files"
assert train_raw.columns[0] == "class"
assert set(train_raw["class"].unique()) == {"neg", "pos"} and set(test_raw["class"].unique()) == {"neg", "pos"}
FEATURES = list(train_raw.columns[1:])
non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(train_raw[c])]
non_numeric_test = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(test_raw[c])]
assert not non_numeric and not non_numeric_test, "Unparsed tokens remain in predictors"

schema_report = {"zip_sha256": zip_sha256, "members": members, "files": provenance, "observed": checks,
                 "expected": EXPECTED, "column_order_identical": True,
                 "train_neg": int((train_raw["class"] == "neg").sum()),
                 "test_neg": int((test_raw["class"] == "neg").sum()),
                 "test_missing_cells": int(test_raw[FEATURES].isna().sum().sum()),
                 "test_duplicate_rows": int(test_raw.duplicated().sum())}
save_json(schema_report, OUT / "schema_check.json")
print(json.dumps(schema_report["observed"], indent=1))
print("All schema checks passed. Header found on line", provenance["train"]["header_line_number_1based"],
      "of each CSV.")

# %%
# Confirm the cost figures against the original description text rather than assuming them.
assert "Cost_1 = 10 and cost_2 = 500" in description
assert "unnessecary" in description and "missing a faulty truck" in description  # spelling as in source
print([ln.strip() for ln in description.splitlines() if "Cost_1" in ln or "cost_2" in ln][:4])

# %% [markdown]
# **Task definition (source-supported only).**
# * One record = one truck-level set of anonymised operational readings (single numerical counters and
#   histogram bins) selected by Scania experts. The source does not document the time window, the vehicle
#   identity, or whether several records can come from the same truck; no identifier column is present.
# * `pos`: the truck had a failure of *a specific component of the APS*. `neg`: the truck had a failure of
#   *components not related to the APS*. The negative class is therefore **not** "healthy trucks".
# * Operational decision supported: *given a record from a truck that has a failure, should a mechanic check the
#   APS component?* A false positive costs an unnecessary check (10 units); a false negative misses an APS
#   fault that "may cause a breakdown" (500 units).
# * The data do not establish *when* a truck will fail, and no anonymised predictor can be given a physical
#   meaning from the source material.

# %% [markdown]
# ## 2. Exploratory analysis — training data only

# %%
X_tr_raw = train_raw[FEATURES]
y_tr = (train_raw["class"] == "pos").astype(int).to_numpy()
POS, NEG = y_tr == 1, y_tr == 0
eda = {}

# --- Class prevalence and the cost of sub-sampling ---
eda["n_pos"], eda["n_neg"] = int(POS.sum()), int(NEG.sum())
eda["prevalence"] = float(POS.mean())
rng = np.random.default_rng(SEED)
sub = []
for n in [1000, 2000, 5000, 10000, 20000, 60000]:
    idx = rng.choice(len(y_tr), size=n, replace=False)
    sub.append({"sample_size": n, "expected_positives": n * eda["prevalence"],
                "positives_in_seeded_random_sample": int(y_tr[idx].sum()),
                "positives_per_validation_fold_if_5fold": n * eda["prevalence"] / N_FOLDS})
sub = pd.DataFrame(sub)
sub.to_csv(TAB / "eda_subsample_positives.csv", index=False)
print(sub.to_string(index=False))

# %%
# --- Missingness ---
miss = X_tr_raw.isna()
eda["total_cells"] = int(miss.size)
eda["missing_cells"] = int(miss.values.sum())
eda["missing_cell_fraction"] = float(miss.values.mean())
eda["complete_rows"] = int((~miss).all(axis=1).sum())
eda["complete_rows_pos"] = int((~miss[POS]).all(axis=1).sum())
eda["complete_rows_neg"] = int((~miss[NEG]).all(axis=1).sum())
eda["rows_with_any_missing"] = int(miss.any(axis=1).sum())
eda["predictors_with_any_missing"] = int(miss.any(axis=0).sum())
eda["predictors_without_missing"] = [c for c in FEATURES if not miss[c].any()]

n_missing = miss.sum(axis=1).to_numpy()
miss_per_record = pd.DataFrame({
    "class": ["neg", "pos"],
    "mean": [n_missing[NEG].mean(), n_missing[POS].mean()],
    "median": [np.median(n_missing[NEG]), np.median(n_missing[POS])],
    "p90": [np.percentile(n_missing[NEG], 90), np.percentile(n_missing[POS], 90)],
    "max": [n_missing[NEG].max(), n_missing[POS].max()],
    "share_zero_missing": [(n_missing[NEG] == 0).mean(), (n_missing[POS] == 0).mean()],
    "share_ge_50_missing": [(n_missing[NEG] >= 50).mean(), (n_missing[POS] >= 50).mean()],
})
miss_per_record.to_csv(TAB / "eda_missing_per_record_by_class.csv", index=False)

# Missingness by predictor, and whether being missing is associated with the positive class
rows = []
for c in FEATURES:
    m = miss[c].to_numpy()
    rows.append({"predictor": c, "missing_fraction": m.mean(),
                 "missing_fraction_pos": m[POS].mean(), "missing_fraction_neg": m[NEG].mean(),
                 "pos_rate_when_missing": y_tr[m].mean() if m.any() else np.nan,
                 "pos_rate_when_present": y_tr[~m].mean() if (~m).any() else np.nan})
miss_by_pred = pd.DataFrame(rows).sort_values("missing_fraction", ascending=False)
miss_by_pred.to_csv(TAB / "eda_missing_by_predictor.csv", index=False)
eda["predictors_missing_over_50pct"] = int((miss_by_pred.missing_fraction > 0.5).sum())
eda["predictors_missing_over_20pct"] = int((miss_by_pred.missing_fraction > 0.2).sum())

# Rows retained if predictors with >X% missing were dropped first, then complete-case deletion
cc_rows = []
for thr in [1.0, 0.5, 0.2, 0.1, 0.05]:
    keep = miss_by_pred.loc[miss_by_pred.missing_fraction <= thr, "predictor"].tolist()
    cc = (~miss[keep]).all(axis=1).to_numpy()
    cc_rows.append({"drop_predictors_missing_above": thr, "predictors_kept": len(keep),
                    "complete_rows": int(cc.sum()), "complete_pos": int(cc[POS].sum()),
                    "complete_neg": int(cc[NEG].sum())})
cc_tab = pd.DataFrame(cc_rows)
cc_tab.to_csv(TAB / "eda_complete_case_scenarios.csv", index=False)
eda["identical_missing_patterns_top5"] = miss.astype(int).astype(str).agg("".join, axis=1).value_counts().head(5).tolist()
print(json.dumps({k: eda[k] for k in ["missing_cells", "missing_cell_fraction", "complete_rows",
                                         "complete_rows_pos", "complete_rows_neg"]}, indent=1))
print(miss_per_record.round(2).to_string(index=False))
print(cc_tab.to_string(index=False))
print(miss_by_pred.head(8).round(3).to_string(index=False))

# %%
# --- Zeros vs missing, constant / near-constant predictors, duplicates, ranges, skew ---
obs = X_tr_raw
zero_frac = (obs == 0).sum() / obs.notna().sum()           # share of *observed* values equal to zero
mode_share = obs.apply(lambda s: s.value_counts(dropna=True).iloc[0] / s.notna().sum())
nunique = obs.nunique(dropna=True)
desc = pd.DataFrame({
    "n_observed": obs.notna().sum(), "n_missing": obs.isna().sum(), "n_unique_observed": nunique,
    "zero_share_of_observed": zero_frac, "modal_value_share_of_observed": mode_share,
    "min": obs.min(), "median": obs.median(), "p99": obs.quantile(0.99), "max": obs.max(),
    "skewness": obs.skew(), "n_negative": (obs < 0).sum(),
    "all_integer_valued": obs.apply(lambda s: bool(np.all(np.mod(s.dropna(), 1) == 0))),
})
desc.index.name = "predictor"
desc.to_csv(TAB / "eda_predictor_summary.csv")
eda["constant_predictors"] = desc.index[desc.n_unique_observed <= 1].tolist()
eda["near_constant_predictors_modal_ge_99pct"] = desc.index[(desc.modal_value_share_of_observed >= 0.99) & (desc.n_unique_observed > 1)].tolist()
eda["predictors_with_negative_values"] = desc.index[desc.n_negative > 0].tolist()
eda["predictors_all_integer_valued"] = int(desc.all_integer_valued.sum())
eda["median_skewness"] = float(desc.skewness.median())
eda["predictors_skew_gt_10"] = int((desc.skewness > 10).sum())
eda["max_observed_value"] = float(desc["max"].max())
eda["predictor_with_max_value"] = desc["max"].idxmax()
eda["median_zero_share"] = float(desc.zero_share_of_observed.median())
eda["observed_zero_cells"] = int((obs == 0).values.sum())
eda["duplicate_full_rows"] = int(train_raw.duplicated().sum())
eda["duplicate_predictor_rows"] = int(X_tr_raw.duplicated().sum())
eda["duplicate_predictor_rows_conflicting_labels"] = int(
    train_raw.groupby(FEATURES, dropna=False)["class"].nunique().gt(1).sum()) if eda["duplicate_predictor_rows"] else 0

# Near-constant predictors: is the rare non-modal value informative? (decides whether to keep them)
nc_rows = []
for c in eda["near_constant_predictors_modal_ge_99pct"]:
    s_ = X_tr_raw[c]; modal = s_.value_counts().index[0]; rare = (s_.notna() & (s_ != modal)).to_numpy()
    nc_rows.append({"predictor": c, "modal_value": modal, "modal_share_of_observed": desc.loc[c, "modal_value_share_of_observed"],
                    "n_non_modal": int(rare.sum()), "pos_among_non_modal": int(y_tr[rare].sum()),
                    "pos_rate_non_modal": float(y_tr[rare].mean())})
near_const = pd.DataFrame(nc_rows); near_const.to_csv(TAB / "eda_near_constant_predictors.csv", index=False)
print(near_const.round(3).to_string(index=False))

# cd_000: constant observed value, but does its presence vary?
cd = X_tr_raw["cd_000"]
eda["cd_000"] = {"observed_unique_values": cd.dropna().unique().tolist(), "n_missing": int(cd.isna().sum()),
                 "n_missing_pos": int(cd[POS].isna().sum()), "n_missing_neg": int(cd[NEG].isna().sum()),
                 "pos_rate_when_missing": float(y_tr[cd.isna().to_numpy()].mean()),
                 "pos_rate_when_present": float(y_tr[cd.notna().to_numpy()].mean())}

# Extreme values: how far is max from p99, per predictor (no deletion; just characterise)
ratio = (desc["max"] / desc["p99"].replace(0, np.nan))
eda["predictors_max_over_10x_p99"] = int((ratio > 10).sum())
# Are rows containing an extreme value (> p99.9 on any predictor) disproportionately positive?
p999 = obs.quantile(0.999)
extreme_row = (obs > p999).any(axis=1).to_numpy()
eda["rows_with_any_value_above_p99_9"] = int(extreme_row.sum())
eda["pos_rate_rows_with_extreme"] = float(y_tr[extreme_row].mean())
eda["pos_rate_rows_without_extreme"] = float(y_tr[~extreme_row].mean())

# Histogram groups (inferred from the Identifier_Bin naming: 7 identifiers with 10 bins each)
prefix = pd.Series([c.split("_")[0] for c in FEATURES])
hist_groups = sorted(prefix.value_counts()[lambda s: s > 1].index.tolist())
eda["histogram_groups_inferred"] = {g: [c for c in FEATURES if c.startswith(g + "_")] for g in hist_groups}
eda["irregular_names"] = [c for c in FEATURES if not (len(c.split("_")) == 2 and len(c.split("_")[1]) == 3)]
print({k: eda[k] for k in ["constant_predictors", "near_constant_predictors_modal_ge_99pct",
                            "predictors_with_negative_values", "duplicate_full_rows", "duplicate_predictor_rows",
                            "median_skewness", "predictors_skew_gt_10", "median_zero_share", "irregular_names",
                            "predictors_max_over_10x_p99", "rows_with_any_value_above_p99_9",
                            "pos_rate_rows_with_extreme", "pos_rate_rows_without_extreme"]})
print("cd_000:", eda["cd_000"])
print("Histogram groups:", list(eda["histogram_groups_inferred"]))

# %%
# --- Selected correlations: rank correlation (Spearman-type: each column ranked on its observed values, then
#     Pearson on ranks over pairwise-complete rows). Rank-based because the values are extremely skewed. ---
corr = X_tr_raw.drop(columns=eda["constant_predictors"]).rank().corr(method="pearson", min_periods=1000)
iu = np.triu_indices_from(corr, k=1)
pairs = pd.DataFrame({"a": corr.index[iu[0]], "b": corr.columns[iu[1]], "spearman": corr.values[iu]}).dropna()
pairs["abs"] = pairs.spearman.abs()
pairs = pairs.sort_values("abs", ascending=False)
pairs.drop(columns="abs").head(30).to_csv(TAB / "eda_top_correlated_pairs.csv", index=False)
eda["pairs_abs_spearman_gt_0_95"] = int((pairs["abs"] > 0.95).sum())
eda["pairs_abs_spearman_gt_0_99"] = int((pairs["abs"] > 0.99).sum())
eda["n_pairs_evaluated"] = int(len(pairs))
# Univariate rank association with the label (point-biserial on ranks), for context only
assoc = X_tr_raw.drop(columns=eda["constant_predictors"]).rank().corrwith(pd.Series(y_tr), method="pearson")
assoc_tab = assoc.abs().sort_values(ascending=False).rename("abs_rank_corr_with_pos").to_frame()
assoc_tab.head(20).to_csv(TAB / "eda_top_univariate_associations.csv")
print(pairs.head(8).to_string(index=False))
print("Pairs |rho|>0.95:", eda["pairs_abs_spearman_gt_0_95"], "of", eda["n_pairs_evaluated"])
print(assoc_tab.head(10).round(3).to_string())
save_json(eda, OUT / "eda_summary.json")

# %%
# --- EDA figures ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.bar(["neg (other failures)", "pos (APS component)"], [eda["n_neg"], eda["n_pos"]], color=[C_GREY, C_ORANGE], width=0.55)
for i, v in enumerate([eda["n_neg"], eda["n_pos"]]):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_ylabel("Training records"); ax.set_title(f"Class balance (positive share {eda['prevalence']:.1%})")
ax = axes[1]
bins = np.arange(0, n_missing.max() + 6, 5)
ax.hist(n_missing[NEG], bins=bins, density=True, alpha=0.75, color=C_GREY, label="neg")
ax.hist(n_missing[POS], bins=bins, density=True, alpha=0.65, color=C_ORANGE, label="pos")
ax.set_xlabel("Missing measurements per record (of 170)"); ax.set_ylabel("Share of class (density)")
ax.set_title("Missing measurements per record, by class"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "01_class_balance_and_missing_per_record.png"); plt.show()

fig, ax = plt.subplots(figsize=(11, 3.8))
mb = miss_by_pred.reset_index(drop=True)
ax.bar(np.arange(len(mb)), mb.missing_fraction_neg, color=C_GREY, width=1.0, label="neg records")
ax.plot(np.arange(len(mb)), mb.missing_fraction_pos, color=C_ORANGE, lw=1.5, label="pos records")
ax.annotate("bm_000–br_000: ~67–83% of negatives missing,\nonly ~7–9% of positives (ab_000, cr_000: equal)", xy=(4, 0.85), xytext=(20, 0.95), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#52514e"))
ax.set_xlabel("Predictors, sorted by overall missing share"); ax.set_ylabel("Share of records missing")
ax.set_title("Missingness by predictor differs sharply by class, in both directions")
ax.set_ylim(0, 1.15); ax.legend(frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "02_missingness_by_predictor.png"); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.hist(desc.zero_share_of_observed.dropna(), bins=20, color=C_BLUE)
ax.set_xlabel("Share of observed values that are exactly zero"); ax.set_ylabel("Number of predictors")
ax.set_title("Genuine zeros are common (missing cells excluded)")
ax = axes[1]
ax.hist(np.log10(desc.skewness.clip(lower=0.01).dropna()), bins=25, color=C_BLUE)
ax.set_xlabel("log10(skewness of observed values)"); ax.set_ylabel("Number of predictors")
ax.set_title(f"Strong right skew (median skewness {eda['median_skewness']:.1f})")
fig.tight_layout(); fig.savefig(FIG / "03_zeros_and_skew.png"); plt.show()

# %% [markdown]
# ### Data dictionary
# One row per column. Descriptions use only what the source states: names are anonymised; there are single
# counters and seven histogram variables named `Identifier_Bin`. The mapping of particular columns to
# histograms is *inferred* from the naming (seven identifiers each have ten bins) and is labelled as such.

# %%
dd = []
dd.append({"column": "class", "position": 1, "role": "target", "parsed_type": "string {neg, pos}",
           "histogram_group": "", "bin_index": "",
           "description": "Target. 'pos' = failure of a specific component of the APS; 'neg' = failure of components not related to the APS (source description, section 4).",
           "physical_meaning": "Documented (see description)", "missing_fraction_train": 0.0,
           "n_unique_observed_train": 2, "zero_share_of_observed_train": np.nan, "min_train": np.nan, "max_train": np.nan,
           "modelling_note": "Encoded pos=1, neg=0."})
for pos_i, c in enumerate(FEATURES, start=2):
    ident, binid = c.split("_", 1)
    in_hist = ident in hist_groups
    note = ""
    if c in eda["constant_predictors"]:
        note = "Observed value constant (single value); excluded as a model input. Its missingness is counted in n_missing."
    elif c in eda["irregular_names"]:
        note = f"Irregular bin suffix '{binid}' (most predictors use three digits); name kept exactly as in source."
    dd.append({
        "column": c, "position": pos_i, "role": "predictor",
        "parsed_type": "integer-valued float (NaN = 'na')" if desc.loc[c, "all_integer_valued"] else "float (NaN = 'na')",
        "histogram_group": ident if in_hist else "",
        "bin_index": binid if in_hist else "",
        "description": (f"Bin {binid} of anonymised histogram variable '{ident}' (histogram membership inferred from Identifier_Bin naming; bin conditions undisclosed)."
                        if in_hist else f"Anonymised operational attribute, identifier '{ident}', bin id '{binid}'; most likely a single numerical counter (not one of the ten-bin groups)."),
        "physical_meaning": "Undisclosed (anonymised for proprietary reasons)",
        "missing_fraction_train": round(float(miss[c].mean()), 5),
        "n_unique_observed_train": int(desc.loc[c, "n_unique_observed"]),
        "zero_share_of_observed_train": round(float(desc.loc[c, "zero_share_of_observed"]), 5),
        "min_train": desc.loc[c, "min"], "max_train": desc.loc[c, "max"], "modelling_note": note})
data_dictionary = pd.DataFrame(dd)
data_dictionary.to_csv(OUT / "data_dictionary.csv", index=False)
assert len(data_dictionary) == 171
print(data_dictionary.head(12).to_string(index=False, max_colwidth=60))

# %% [markdown]
# ## 3. Modelling set-up (shared by every experiment)
#
# * **Features.** All 169 predictors with a varying observed value are retained; `cd_000` is dropped because its
#   observed value is a single constant. No data-derived filter is used, so nothing has to be refitted inside
#   folds for feature selection. Sparse predictors are kept because their *missingness* is associated with the
#   positive class (Section 2), and boosting can use NaN directly.
# * **Missing count (Q1).** `n_missing` = number of `na` cells across the 170 original predictors, computed
#   row-by-row *before* any imputation. It uses no information from other rows, so it cannot leak across folds.
# * **Folds.** One `StratifiedKFold(5, shuffle=True, random_state=42)` assignment, saved to disk and reused for
#   every experiment (paired comparisons).
# * **Threshold rule.** Scores are out-of-fold (OOF) `predict_proba` outputs, treated as model scores (their
#   calibration is not evaluated). The cost-minimising score cut-off is found by
#   exhaustive search over the distinct scores (flag if score ≥ t). Tie-break: lowest cost → fewest missed faults
#   → highest threshold (fewest inspections). The reported threshold is the midpoint between the chosen cut
#   score and the next lower distinct score.
# * **Two validation estimates per configuration.**
#   *Pooled-OOF cost*: threshold tuned on, and evaluated on, the same 60,000 OOF scores — optimistic.
#   *Cross-fitted cost*: for each fold k the threshold is tuned on the pooled OOF scores of the other four folds and
#   applied to fold k's OOF scores. Fold k's records are never used to choose its threshold, but this is not fully
#   nested: fold k's labels helped train the four models whose scores were used to choose that threshold (see
#   follow-up 2 for a nested design). Hyper-parameter and
#   feature choices are made on the cross-fitted cost, so that figure itself carries selection optimism; the
#   official test set is the only independent estimate.

# %%
X_tr = X_tr_raw.drop(columns=eda["constant_predictors"]).copy()
MODEL_FEATURES = list(X_tr.columns)
X_tr_count = X_tr.copy()
X_tr_count["n_missing"] = X_tr_raw.isna().sum(axis=1).to_numpy()  # computed BEFORE any imputation
print("Model predictors:", len(MODEL_FEATURES), "| with missing count:", X_tr_count.shape[1])

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
FOLDS = list(skf.split(X_tr, y_tr))
fold_id = np.empty(len(y_tr), dtype=int)
for k, (_, va) in enumerate(FOLDS):
    fold_id[va] = k
pd.DataFrame({"row_index": np.arange(len(y_tr)), "fold": fold_id, "y": y_tr}).to_csv(TAB / "cv_fold_assignment.csv", index=False)
print(pd.crosstab(fold_id, y_tr, margins=True).rename(columns={0: "neg", 1: "pos"}))

def confusion(y, flag):
    y = np.asarray(y).astype(bool); flag = np.asarray(flag).astype(bool)
    tp = int((y & flag).sum()); fp = int((~y & flag).sum()); fn = int((y & ~flag).sum()); tn = int((~y & ~flag).sum())
    return tp, fp, fn, tn

def metrics(y, flag, scores=None):
    tp, fp, fn, tn = confusion(y, flag)
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    cost = COST_FP * fp + COST_FN * fn
    out = {"n": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "total_cost": cost,
           "cost_per_1000": 1000 * cost / n, "precision": prec, "recall": rec, "f1": f1,
           "accuracy": (tp + tn) / n}
    out["average_precision"] = float(average_precision_score(y, scores)) if scores is not None and np.ptp(scores) > 0 else np.nan
    return out

def best_threshold(y, s):
    """Exhaustive cost-minimising threshold over distinct scores. Rule: flag if score >= t.
    Tie-break: lowest cost, then fewest FN, then highest threshold. Returns midpoint threshold."""
    y = np.asarray(y).astype(int); s = np.asarray(s, dtype=float)
    uniq = np.unique(s)[::-1]                       # descending distinct scores
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    # number flagged when cutting at each distinct score (all s >= u)
    n_flag = np.searchsorted(-s_sorted, -uniq, side="right")
    tp = np.concatenate([[0], np.cumsum(y_sorted)])[n_flag]
    fp = n_flag - tp
    P = y.sum()
    fn = P - tp
    cost = COST_FP * fp + COST_FN * fn
    # include "flag nothing" option
    cost = np.concatenate([[COST_FN * P], cost]); fn_all = np.concatenate([[P], fn])
    cut = np.concatenate([[np.inf], uniq])
    best = np.flatnonzero(cost == cost.min())
    best = best[fn_all[best] == fn_all[best].min()]
    i = best.min()                                  # earliest index = highest threshold among ties
    if np.isinf(cut[i]):
        return float(np.nextafter(uniq[0], np.inf)), int(cost[i])
    lower = uniq[i] if i < len(uniq) else 0.0      # cut[i] == uniq[i-1]; next lower distinct score is uniq[i]
    return float((cut[i] + lower) / 2), int(cost[i])

def cost_at(y, s, t):
    tp, fp, fn, tn = confusion(y, np.asarray(s) >= t)
    return COST_FP * fp + COST_FN * fn

# Self-test of the threshold search against a brute-force grid on synthetic scores
_r = np.random.default_rng(0); _y = _r.random(3000) < 0.05; _s = np.round(_r.random(3000) * 0.5 + _y * 0.3, 3)
_t, _c = best_threshold(_y, _s)
_brute = min(cost_at(_y, _s, u) for u in np.unique(_s))
assert _c == _brute == cost_at(_y, _s, _t), (_c, _brute)
print("Threshold search self-test passed.")

# %%
def make_lr(C, log_transform):
    steps = []
    if log_transform:
        # All predictors are non-negative (verified in Section 2), so log1p is defined; it tames the heavy skew.
        steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    steps += [("impute", SimpleImputer(strategy="median")),   # medians learned on the training fold only
              ("scale", StandardScaler()),
              ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=3000))]
    return Pipeline(steps)

def make_hgb(learning_rate, max_leaf_nodes):
    # Native NaN handling: at each split, missing values are sent to whichever side reduces loss more.
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
                                          max_iter=200, early_stopping=False, random_state=SEED)

def run_cv(name, factory, params, X):
    """Fit on 4 folds, score the 5th, for every fold. Returns OOF scores and a per-fold/summary record."""
    oof = np.zeros(len(y_tr)); fold_rows = []; conv_warn = 0; t0 = time.time()
    for k, (tr_idx, va_idx) in enumerate(FOLDS):
        model = factory(**params)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X.iloc[tr_idx], y_tr[tr_idx])
        nconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        conv_warn += nconv
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        n_iter = None
        if hasattr(model, "named_steps"):
            n_iter = int(np.max(model.named_steps["clf"].n_iter_))
        fold_rows.append({"fold": k, "convergence_warnings": nconv, "n_iter": n_iter,
                          "fit_train_ap": None})
    elapsed = time.time() - t0
    # pooled-OOF threshold (optimistic) and cross-fitted per-fold evaluation
    t_pool, c_pool = best_threshold(y_tr, oof)
    for k, (_, va_idx) in enumerate(FOLDS):
        other = fold_id != k
        t_k, _ = best_threshold(y_tr[other], oof[other])
        mk = metrics(y_tr[va_idx], oof[va_idx] >= t_k, oof[va_idx])
        m05 = metrics(y_tr[va_idx], oof[va_idx] >= DEFAULT_THRESHOLD)
        fold_rows[k].update({"crossfit_threshold": t_k, "crossfit_cost": mk["total_cost"], "crossfit_FN": mk["FN"],
                             "crossfit_FP": mk["FP"], "fold_average_precision": mk["average_precision"],
                             "cost_at_0.50": m05["total_cost"], "FN_at_0.50": m05["FN"], "FP_at_0.50": m05["FP"]})
    folds_df = pd.DataFrame(fold_rows).drop(columns="fit_train_ap")
    folds_df.insert(0, "config", name)
    pooled = metrics(y_tr, oof >= t_pool, oof)
    at05 = metrics(y_tr, oof >= DEFAULT_THRESHOLD, oof)
    summary = {"config": name, **{f"param_{k}": v for k, v in params.items()}, "n_features": X.shape[1],
               "oof_average_precision": pooled["average_precision"],
               "pooled_threshold": t_pool, "pooled_oof_cost": c_pool,
               "pooled_FN": pooled["FN"], "pooled_FP": pooled["FP"],
               "crossfit_cost_total": int(folds_df.crossfit_cost.sum()),
               "crossfit_cost_fold_mean": folds_df.crossfit_cost.mean(), "crossfit_cost_fold_sd": folds_df.crossfit_cost.std(ddof=1),
               "crossfit_cost_fold_min": int(folds_df.crossfit_cost.min()), "crossfit_cost_fold_max": int(folds_df.crossfit_cost.max()),
               "crossfit_FN_total": int(folds_df.crossfit_FN.sum()), "crossfit_FP_total": int(folds_df.crossfit_FP.sum()),
               "oof_cost_at_0.50": at05["total_cost"], "oof_FN_at_0.50": at05["FN"], "oof_FP_at_0.50": at05["FP"],
               "convergence_warnings": conv_warn, "fit_seconds": round(elapsed, 1)}
    assert summary["crossfit_cost_total"] == COST_FP * summary["crossfit_FP_total"] + COST_FN * summary["crossfit_FN_total"]
    print(f"{name:<45} AP={summary['oof_average_precision']:.3f} crossfit={summary['crossfit_cost_total']:>7,} "
          f"pooled={c_pool:>7,} @t={t_pool:.4f} cost@0.5={at05['total_cost']:>7,} conv_warn={conv_warn} ({elapsed:.0f}s)")
    return oof, summary, folds_df

# %% [markdown]
# ### Benchmarks on the training folds

# %%
bench_rows = []
for name, flag in [("Benchmark: flag no records", np.zeros(len(y_tr), bool)),
                   ("Benchmark: flag every record", np.ones(len(y_tr), bool))]:
    m = metrics(y_tr, flag); m["config"] = name; bench_rows.append(m)
bench_cv = pd.DataFrame(bench_rows)[["config", "n", "TP", "FP", "FN", "TN", "total_cost", "cost_per_1000"]]
bench_cv.to_csv(TAB / "cv_benchmarks.csv", index=False)
print(bench_cv.to_string(index=False))

# %% [markdown]
# ### Hyper-parameter grids (both evaluated on the identical folds, without the missing count)
# * Logistic regression (L2): input transform ∈ {none, log1p} × C ∈ {0.01, 0.1, 1.0}.
# * Histogram gradient boosting: learning rate ∈ {0.05, 0.1} × max_leaf_nodes ∈ {15, 31, 63}; 200 iterations,
#   no early stopping (keeps every fit deterministic and identical across folds).
# * Selection rule (fixed in advance): lowest total cross-fitted cost; tie → lower pooled-OOF cost → simpler model
#   (smaller C / fewer leaves).

# %%
LR_GRID = [{"C": C, "log_transform": lt} for lt in (False, True) for C in (0.01, 0.1, 1.0)]
HGB_GRID = [{"learning_rate": lr, "max_leaf_nodes": L} for lr in (0.05, 0.1) for L in (15, 31, 63)]

summaries, fold_tables, oof_store = [], [], {}
for p in LR_GRID:
    name = f"LR C={p['C']} {'log1p' if p['log_transform'] else 'raw'}"
    oof, s, f = run_cv(name, make_lr, p, X_tr); s["algorithm"] = "logistic_regression"; s["missing_count"] = False
    summaries.append(s); fold_tables.append(f); oof_store[name] = oof
for p in HGB_GRID:
    name = f"HGB lr={p['learning_rate']} leaves={p['max_leaf_nodes']}"
    oof, s, f = run_cv(name, make_hgb, p, X_tr); s["algorithm"] = "hist_gradient_boosting"; s["missing_count"] = False
    summaries.append(s); fold_tables.append(f); oof_store[name] = oof

grid = pd.DataFrame(summaries)
grid.to_csv(TAB / "cv_grid_results.csv", index=False)
pd.concat(fold_tables).to_csv(TAB / "cv_grid_fold_results.csv", index=False)

def select(df):
    df = df.copy()
    df["_complexity"] = df.get("param_C", pd.Series(0, index=df.index)).fillna(0) + df.get("param_max_leaf_nodes", pd.Series(0, index=df.index)).fillna(0)
    return df.sort_values(["crossfit_cost_total", "pooled_oof_cost", "_complexity"]).iloc[0]

best_lr = select(grid[grid.algorithm == "logistic_regression"])
best_hgb = select(grid[grid.algorithm == "hist_gradient_boosting"])
print("\nSelected LR :", best_lr.config, "| crossfit cost", best_lr.crossfit_cost_total)
print("Selected HGB:", best_hgb.config, "| crossfit cost", best_hgb.crossfit_cost_total)

# %% [markdown]
# ## Q1 — Does a row-level count of missing measurements lower maintenance cost?
# Same selected configuration, same folds, same threshold rule; the only change is the extra `n_missing` column.
# Adoption rule fixed in advance: add `n_missing` to a model's final feature set only if it lowers the total
# cross-fitted cost **and** does not raise the cross-fitted cost in a majority (≥3) of the five folds.

# %%
def params_of(row, algo):
    if algo == "logistic_regression":
        return {"C": float(row.param_C), "log_transform": bool(row.param_log_transform)}
    return {"learning_rate": float(row.param_learning_rate), "max_leaf_nodes": int(row.param_max_leaf_nodes)}

q1_rows, q1_folds = [], []
final_spec = {}
for algo, row, factory in [("logistic_regression", best_lr, make_lr), ("hist_gradient_boosting", best_hgb, make_hgb)]:
    p = params_of(row, algo)
    name = row.config + " + n_missing"
    oof, s, f = run_cv(name, factory, p, X_tr_count); s["algorithm"] = algo; s["missing_count"] = True
    oof_store[name] = oof; q1_folds.append(f)
    base_f = pd.concat(fold_tables).query("config == @row.config").reset_index(drop=True)
    diff = f.crossfit_cost.to_numpy() - base_f.crossfit_cost.to_numpy()
    adopt = (s["crossfit_cost_total"] < row.crossfit_cost_total) and ((diff > 0).sum() < 3)
    q1_rows.append({"algorithm": algo, "config": row.config,
                    "crossfit_cost_without": int(row.crossfit_cost_total), "crossfit_cost_with": s["crossfit_cost_total"],
                    "change": s["crossfit_cost_total"] - int(row.crossfit_cost_total),
                    "pooled_cost_without": int(row.pooled_oof_cost), "pooled_cost_with": s["pooled_oof_cost"],
                    "AP_without": row.oof_average_precision, "AP_with": s["oof_average_precision"],
                    "FN_without": int(row.crossfit_FN_total), "FN_with": s["crossfit_FN_total"],
                    "FP_without": int(row.crossfit_FP_total), "FP_with": s["crossfit_FP_total"],
                    "folds_improved": int((diff < 0).sum()), "folds_worse": int((diff > 0).sum()), "folds_equal": int((diff == 0).sum()),
                    "per_fold_change": diff.tolist(), "adopted": bool(adopt)})
    final_spec[algo] = {"config": name if adopt else row.config, "params": p, "missing_count": bool(adopt),
                        "summary": s if adopt else row.to_dict(), "alt_config": row.config if adopt else name}
q1 = pd.DataFrame(q1_rows)
q1.to_csv(TAB / "q1_missing_count_experiment.csv", index=False)
pd.concat(q1_folds).to_csv(TAB / "q1_missing_count_fold_results.csv", index=False)
print(q1.drop(columns=["per_fold_change"]).T.to_string())

# %% [markdown]
# ## Q2 — Logistic regression or gradient boosting?
# Both final development configurations (after Q1) are compared on the same folds with the same threshold rule.
# The comparison is informative because the two families make opposite assumptions: logistic regression is
# linear and additive in the (log-scaled, standardised, median-imputed) inputs, needs imputation and scaling,
# and cannot represent interactions unless they are engineered; boosting builds axis-aligned trees on binned
# values, so it is insensitive to monotone rescaling and skew, captures non-linearity and interactions
# automatically, and routes missing values natively.

# %%
lr_name, hgb_name = final_spec["logistic_regression"]["config"], final_spec["hist_gradient_boosting"]["config"]
all_folds = pd.concat(fold_tables + q1_folds)
lr_f = all_folds.query("config == @lr_name").reset_index(drop=True)
hgb_f = all_folds.query("config == @hgb_name").reset_index(drop=True)
q2 = pd.DataFrame({"fold": range(N_FOLDS),
                   "LR_crossfit_cost": lr_f.crossfit_cost, "HGB_crossfit_cost": hgb_f.crossfit_cost,
                   "HGB_minus_LR": hgb_f.crossfit_cost - lr_f.crossfit_cost,
                   "LR_AP": lr_f.fold_average_precision, "HGB_AP": hgb_f.fold_average_precision})
q2.to_csv(TAB / "q2_model_comparison_folds.csv", index=False)
lr_s, hgb_s = final_spec["logistic_regression"]["summary"], final_spec["hist_gradient_boosting"]["summary"]
q2_summary = {"LR_config": lr_name, "HGB_config": hgb_name,
              "LR_crossfit_cost_total": int(lr_s["crossfit_cost_total"]), "HGB_crossfit_cost_total": int(hgb_s["crossfit_cost_total"]),
              "LR_pooled_oof_cost": int(lr_s["pooled_oof_cost"]), "HGB_pooled_oof_cost": int(hgb_s["pooled_oof_cost"]),
              "LR_oof_AP": float(lr_s["oof_average_precision"]), "HGB_oof_AP": float(hgb_s["oof_average_precision"]),
              "folds_HGB_cheaper": int((q2.HGB_minus_LR < 0).sum()), "mean_fold_difference": float(q2.HGB_minus_LR.mean()),
              "sd_fold_difference": float(q2.HGB_minus_LR.std(ddof=1))}
RECOMMENDED = "hist_gradient_boosting" if q2_summary["HGB_crossfit_cost_total"] < q2_summary["LR_crossfit_cost_total"] else "logistic_regression"
q2_summary["recommended_algorithm_from_training_data"] = RECOMMENDED
save_json(q2_summary, TAB / "q2_model_comparison_summary.json")
print(q2.round(3).to_string(index=False)); print(json.dumps(q2_summary, indent=1))

# %% [markdown]
# ## Q3 — Validation-selected threshold vs 0.50 (same scores)

# %%
rec_name = final_spec[RECOMMENDED]["config"]
oof_rec = oof_store[rec_name]
t_rec, _ = best_threshold(y_tr, oof_rec)
m_tuned = metrics(y_tr, oof_rec >= t_rec, oof_rec); m_05 = metrics(y_tr, oof_rec >= DEFAULT_THRESHOLD, oof_rec)
rec_folds = all_folds.query("config == @rec_name")
q3_val = {"model": rec_name, "scores": "pooled out-of-fold, 60,000 training records",
          "threshold_selected": t_rec, "threshold_default": DEFAULT_THRESHOLD,
          "pooled": {"at_0.50": m_05, "at_selected": m_tuned,
                     "flagged_at_0.50": m_05["TP"] + m_05["FP"], "flagged_at_selected": m_tuned["TP"] + m_tuned["FP"],
                     "additional_inspections": (m_tuned["TP"] + m_tuned["FP"]) - (m_05["TP"] + m_05["FP"]),
                     "additional_faults_caught": m_tuned["TP"] - m_05["TP"], "additional_false_alarms": m_tuned["FP"] - m_05["FP"],
                     "cost_change": m_tuned["total_cost"] - m_05["total_cost"]},
          "crossfit": {"cost_at_0.50": int(rec_folds["cost_at_0.50"].sum()), "cost_crossfit_threshold": int(rec_folds.crossfit_cost.sum()),
                       "FN_at_0.50": int(rec_folds["FN_at_0.50"].sum()), "FN_crossfit": int(rec_folds.crossfit_FN.sum()),
                       "FP_at_0.50": int(rec_folds["FP_at_0.50"].sum()), "FP_crossfit": int(rec_folds.crossfit_FP.sum()),
                       "folds_cheaper_with_tuned_threshold": int((rec_folds.crossfit_cost < rec_folds["cost_at_0.50"]).sum())}}
save_json(q3_val, TAB / "q3_threshold_validation.json")
print(json.dumps(q3_val["pooled"] | {"crossfit": q3_val["crossfit"]}, indent=1, default=str))

# %%
# Validation cost-versus-threshold figure (pooled OOF scores, both final development models)
grid_t = np.geomspace(1e-5, 0.999, 300)
fig, ax = plt.subplots(figsize=(9, 4.2))
for algo, col in [("logistic_regression", C_BLUE), ("hist_gradient_boosting", C_ORANGE)]:
    nm = final_spec[algo]["config"]; s = oof_store[nm]
    ax.plot(grid_t, [cost_at(y_tr, s, t) for t in grid_t], color=col, lw=2, label=nm)
    tb, cb = best_threshold(y_tr, s)
    ax.scatter([tb], [cb], color=col, s=60, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate(f"t={tb:.2g}\ncost {cb:,}", (tb, cb), textcoords="offset points", xytext=(8, 10), fontsize=8)
ax.axvline(DEFAULT_THRESHOLD, color=C_GREY, ls="--", lw=1); ax.text(DEFAULT_THRESHOLD + 0.01, ax.get_ylim()[1] * 0.92, "default 0.50", fontsize=8, color="#52514e")
ax.axhline(COST_FN * POS.sum(), color=C_GREY, ls=":", lw=1); ax.text(0.7, COST_FN * POS.sum() * 1.02, "flag no records", fontsize=8, color="#52514e")
ax.set_xscale("log"); ax.set_xlabel("Inspection threshold (flag if score ≥ t), log scale")
ax.set_ylabel("Total cost on 60,000 OOF records"); ax.set_ylim(0, COST_FN * POS.sum() * 1.1)
ax.set_title("Validation (out-of-fold) cost versus threshold"); ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "04_validation_cost_vs_threshold.png"); plt.show()

# Fold-level variation figure
fig, ax = plt.subplots(figsize=(9, 3.6))
show = grid.sort_values(["algorithm", "crossfit_cost_total"])
fdf = pd.concat(fold_tables)
for i, nm in enumerate(show.config):
    v = fdf.query("config == @nm").crossfit_cost
    col = C_BLUE if nm.startswith("LR") else C_ORANGE
    ax.scatter(np.full(len(v), i), v, color=col, s=18, alpha=0.8)
    ax.scatter([i], [v.mean()], color="black", marker="_", s=250)
ax.set_xticks(range(len(show))); ax.set_xticklabels(show.config, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Cross-fitted cost per fold\n(12,000 records)"); ax.set_title("Variation across the five validation folds (dot = fold, bar = mean)")
fig.tight_layout(); fig.savefig(FIG / "05_cv_fold_variation.png"); plt.show()

# %%
# Save every configuration's out-of-fold scores so the validation analysis can be reused without refitting.
oof_df = pd.DataFrame(oof_store); oof_df.insert(0, "fold", fold_id); oof_df.insert(0, "y", y_tr)
oof_df.to_csv(TAB / "oof_scores_all_configs.csv.gz", index=False, float_format="%.17g")

# %% [markdown]
# ## 4. Freeze the choices
# Everything below this cell uses the official test set. Nothing above is changed after this point.

# %%
frozen = {"frozen_at_unix": time.time(), "seed": SEED, "features_dropped": eda["constant_predictors"],
          "recommended_algorithm": RECOMMENDED,
          "models": {}, "test_comparisons_prespecified": [
              "Benchmark: flag no records", "Benchmark: flag every record",
              "LR selected @0.50", "LR selected @validation threshold",
              "HGB selected @0.50", "HGB selected @validation threshold",
              "Q1 alternative of each selected model @its own validation threshold (reported, not used for choice)"]}
for algo in ("logistic_regression", "hist_gradient_boosting"):
    fs = final_spec[algo]
    t_sel, c_sel = best_threshold(y_tr, oof_store[fs["config"]])
    t_alt, _ = best_threshold(y_tr, oof_store[fs["alt_config"]])
    frozen["models"][algo] = {"config": fs["config"], "params": fs["params"], "missing_count": fs["missing_count"],
                              "threshold": t_sel, "pooled_oof_cost_at_threshold": c_sel,
                              "alt_config": fs["alt_config"], "alt_missing_count": not fs["missing_count"], "alt_threshold": t_alt}
save_json(frozen, OUT / "frozen_choices.json")
print(json.dumps(frozen["models"], indent=1))

# %% [markdown]
# ## 5. Official test set
# ### Implementation check: always-negative predictions must give TN 15,625, FP 0, FN 375, TP 0, cost 187,500.

# %%
y_te = (test_raw["class"] == "pos").astype(int).to_numpy()
chk = metrics(y_te, np.zeros(len(y_te), bool))
assert (chk["TN"], chk["FP"], chk["FN"], chk["TP"], chk["total_cost"]) == (15625, 0, 375, 0, 187500), chk
print("Always-negative check passed:", {k: chk[k] for k in ["TN", "FP", "FN", "TP", "total_cost"]})

X_te = test_raw[FEATURES].drop(columns=eda["constant_predictors"]).copy()
X_te_count = X_te.copy(); X_te_count["n_missing"] = test_raw[FEATURES].isna().sum(axis=1).to_numpy()

# %%
# Refit each frozen configuration (and its Q1 alternative) on all 60,000 training records.
final_models, test_scores, train_scores = {}, {}, {}
for algo, factory in [("logistic_regression", make_lr), ("hist_gradient_boosting", make_hgb)]:
    fz = frozen["models"][algo]
    for which, cnt in [("selected", fz["missing_count"]), ("alt", fz["alt_missing_count"])]:
        Xa, Xb = (X_tr_count, X_te_count) if cnt else (X_tr, X_te)
        m = factory(**fz["params"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m.fit(Xa, y_tr)
        nconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        final_models[(algo, which)] = m
        test_scores[(algo, which)] = m.predict_proba(Xb)[:, 1]
        train_scores[(algo, which)] = m.predict_proba(Xa)[:, 1]
        print(f"Refit {algo}/{which}: missing_count={cnt}, convergence warnings={nconv}")

rows = []
def add_row(label, split, y, flag, scores, threshold, model):
    m = metrics(y, flag, scores); m.update({"model": label, "split": split, "threshold": threshold, "algorithm": model}); rows.append(m)

for split, y in [("test", y_te)]:
    add_row("Benchmark: flag no records", split, y, np.zeros(len(y), bool), None, None, "benchmark")
    add_row("Benchmark: flag every record", split, y, np.ones(len(y), bool), None, None, "benchmark")
for algo, short in [("logistic_regression", "LR"), ("hist_gradient_boosting", "HGB")]:
    fz = frozen["models"][algo]
    for split, y, S in [("fitted-training", y_tr, train_scores), ("test", y_te, test_scores)]:
        s = S[(algo, "selected")]
        add_row(f"{short} selected ({fz['config']}) @0.50", split, y, s >= DEFAULT_THRESHOLD, s, DEFAULT_THRESHOLD, algo)
        add_row(f"{short} selected ({fz['config']}) @validation threshold", split, y, s >= fz["threshold"], s, fz["threshold"], algo)
    s = test_scores[(algo, "alt")]
    add_row(f"{short} Q1 alternative ({fz['alt_config']}) @its validation threshold", "test", y_te, s >= fz["alt_threshold"], s, fz["alt_threshold"], algo)

# cross-validation rows for the same configurations (from development)
for algo, short in [("logistic_regression", "LR"), ("hist_gradient_boosting", "HGB")]:
    fz = frozen["models"][algo]; s = oof_store[fz["config"]]
    add_row(f"{short} selected ({fz['config']}) @0.50", "cross-validation (OOF)", y_tr, s >= DEFAULT_THRESHOLD, s, DEFAULT_THRESHOLD, algo)
    add_row(f"{short} selected ({fz['config']}) @validation threshold", "cross-validation (OOF, pooled, optimistic)", y_tr, s >= fz["threshold"], s, fz["threshold"], algo)
for nm, flag in [("Benchmark: flag no records", np.zeros(len(y_tr), bool)), ("Benchmark: flag every record", np.ones(len(y_tr), bool))]:
    add_row(nm, "cross-validation (OOF)", y_tr, flag, None, None, "benchmark")

results = pd.DataFrame(rows)[["split", "model", "algorithm", "threshold", "n", "TP", "FP", "FN", "TN", "total_cost",
                              "cost_per_1000", "precision", "recall", "f1", "average_precision", "accuracy"]]
results.to_csv(TAB / "final_results_all_splits.csv", index=False)
test_table = results.query("split == 'test'").reset_index(drop=True)
test_table.to_csv(TAB / "final_test_comparison.csv", index=False)
pd.set_option("display.width", 250)
print(test_table.drop(columns=["algorithm", "split"]).round(4).to_string(index=False))
print()
print(results.query("split != 'test'").drop(columns=["algorithm"]).round(4).to_string(index=False))

# %%
# ---- Verification of every test row ----
for _, r in results.iterrows():
    assert r.TP + r.FP + r.FN + r.TN == r.n
    assert r.total_cost == COST_FP * r.FP + COST_FN * r.FN
    if r.split == "test":
        assert r.n == 16000 and r.TP + r.FN == 375
    else:
        assert r.n == 60000 and r.TP + r.FN == 1000
print("Verified: confusion counts sum to split size; test TP+FN = 375 in every row; all costs recompute from FP and FN.")

# %%
# Recommended operating point: confusion matrix and manager summary
rec_fz = frozen["models"][RECOMMENDED]
s_rec = test_scores[(RECOMMENDED, "selected")]
flag_rec = s_rec >= rec_fz["threshold"]
m_rec = metrics(y_te, flag_rec, s_rec)
m_rec05 = metrics(y_te, s_rec >= DEFAULT_THRESHOLD, s_rec)
bench_none = metrics(y_te, np.zeros(len(y_te), bool)); bench_all = metrics(y_te, np.ones(len(y_te), bool))

fig, ax = plt.subplots(figsize=(4.8, 4.2))
cm = np.array([[m_rec["TN"], m_rec["FP"]], [m_rec["FN"], m_rec["TP"]]])
ax.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
labels = [["Correctly not flagged\n(TN)", "Unnecessary inspection\n(FP)"], ["Missed APS fault\n(FN)", "APS fault caught\n(TP)"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center", fontsize=8.5,
                color="white" if cm[i, j] > 1000 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted: neg\n(no flag)", "Predicted: pos\n(flag)"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual: neg", "Actual: pos"])
ax.set_title(f"Test set, {rec_fz['config']}\nthreshold {rec_fz['threshold']:.4f}, cost {m_rec['total_cost']:,}", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "06_confusion_matrix_recommended_test.png"); plt.show()

# Model-comparison figure (test)
fig, ax = plt.subplots(figsize=(9, 4.2))
tt = test_table.copy()
cols = [C_GREY if a == "benchmark" else (C_BLUE if a == "logistic_regression" else C_ORANGE) for a in tt.algorithm]
ypos = np.arange(len(tt))[::-1]
ax.barh(ypos, tt.total_cost, color=cols, height=0.6)
for yv, (_, r) in zip(ypos, tt.iterrows()):
    ax.text(r.total_cost + 2000, yv, f"{r.total_cost:,}  (FN {r.FN}, FP {r.FP:,})", va="center", fontsize=8)
ax.set_yticks(ypos); ax.set_yticklabels([m.replace(" (", "\n(") for m in tt.model], fontsize=7)
ax.set_xlabel("Total cost on the 16,000-record test set (10×FP + 500×FN)")
ax.set_xlim(0, tt.total_cost.max() * 1.35); ax.set_title("Official test set: total cost by approach (lower is better)")
fig.tight_layout(); fig.savefig(FIG / "07_test_cost_comparison.png"); plt.show()

# %%
# Save test scores, and report how sensitive cost is to the frozen threshold (reported only; nothing is re-chosen).
pd.DataFrame({"y": y_te, **{f"{a}_{w}": v for (a, w), v in test_scores.items()}}).to_csv(
    TAB / "test_scores_final_models.csv.gz", index=False, float_format="%.17g")
sens = []
for mult in [0.25, 0.5, 1.0, 2.0, 4.0]:
    t = rec_fz["threshold"] * mult
    for split, y, s_ in [("cross-validation (pooled OOF)", y_tr, oof_store[rec_fz["config"]]), ("test", y_te, s_rec)]:
        m = metrics(y, s_ >= t)
        sens.append({"threshold_multiplier": mult, "threshold": t, "split": split, "FN": m["FN"], "FP": m["FP"],
                     "total_cost": m["total_cost"], "cost_per_1000": m["cost_per_1000"]})
sens = pd.DataFrame(sens); sens.to_csv(TAB / "threshold_sensitivity_recommended.csv", index=False)
print(sens.round(5).to_string(index=False))

# %%
# ---- Missed faults and false alarms (recommended model, test set) ----
te_nmiss = test_raw[FEATURES].isna().sum(axis=1).to_numpy()
groups = {"TP (caught)": y_te.astype(bool) & flag_rec, "FN (missed)": y_te.astype(bool) & ~flag_rec,
          "FP (false alarm)": ~y_te.astype(bool) & flag_rec, "TN": ~y_te.astype(bool) & ~flag_rec}
err = pd.DataFrame([{"group": g, "n": int(m.sum()), "score_median": float(np.median(s_rec[m])) if m.any() else np.nan,
                     "score_min": float(s_rec[m].min()) if m.any() else np.nan, "score_max": float(s_rec[m].max()) if m.any() else np.nan,
                     "n_missing_median": float(np.median(te_nmiss[m])) if m.any() else np.nan,
                     "n_missing_mean": float(te_nmiss[m].mean()) if m.any() else np.nan} for g, m in groups.items()])
fn_mask = groups["FN (missed)"]
err_detail = {"FN_scores_sorted": np.sort(s_rec[fn_mask]).round(5).tolist(),
              "FN_within_factor_2_of_threshold": int((s_rec[fn_mask] >= rec_fz["threshold"] / 2).sum()),
              "FN_below_0.001": int((s_rec[fn_mask] < 0.001).sum()),
              "FP_scores_above_0.5": int((s_rec[groups["FP (false alarm)"]] >= 0.5).sum())}
err.to_csv(TAB / "error_analysis_groups.csv", index=False); save_json(err_detail, TAB / "error_analysis_detail.json")
print(err.round(4).to_string(index=False)); print(err_detail)

# %%
# ---- Influential anonymised predictors (association only, not physical explanation) ----
rec_model = final_models[(RECOMMENDED, "selected")]
Xte_rec = X_te_count if rec_fz["missing_count"] else X_te
pi = permutation_importance(rec_model, Xte_rec, y_te, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"predictor": Xte_rec.columns, "AP_drop_mean": pi.importances_mean, "AP_drop_sd": pi.importances_std}).sort_values("AP_drop_mean", ascending=False)
imp.to_csv(TAB / "permutation_importance_test.csv", index=False)
lr_model = final_models[("logistic_regression", "selected")]
lr_cols = X_tr_count.columns if frozen["models"]["logistic_regression"]["missing_count"] else X_tr.columns
coef = pd.DataFrame({"predictor": lr_cols, "coef_standardised": lr_model.named_steps["clf"].coef_[0]})
coef["abs"] = coef.coef_standardised.abs(); coef = coef.sort_values("abs", ascending=False).drop(columns="abs")
coef.to_csv(TAB / "logistic_regression_coefficients.csv", index=False)
top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(top.predictor, top.AP_drop_mean, xerr=top.AP_drop_sd, color=C_ORANGE if RECOMMENDED == "hist_gradient_boosting" else C_BLUE)
ax.set_xlabel("Drop in test average precision when the column is shuffled (mean ± sd, 5 repeats)")
ax.set_title("Most influential anonymised predictors (association, not cause)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "08_permutation_importance.png"); plt.show()
print(imp.head(15).round(4).to_string(index=False)); print(coef.head(10).round(3).to_string(index=False))
hist_share = imp.head(15).predictor.map(lambda c: c.split("_")[0] in hist_groups).mean()
print(f"Share of top-15 predictors that are inferred histogram bins: {hist_share:.0%}")

# %%
# ---- Manager-facing headline (all numbers taken from the computed results) ----
headline = {
    "recommended_model": rec_fz["config"], "threshold": rec_fz["threshold"],
    "test_faults_total": int(y_te.sum()), "faults_caught": m_rec["TP"], "faults_missed": m_rec["FN"],
    "unnecessary_inspections": m_rec["FP"], "total_flags": m_rec["TP"] + m_rec["FP"],
    "total_cost": m_rec["total_cost"], "cost_per_1000": m_rec["cost_per_1000"],
    "vs_flag_none": {"cost": bench_none["total_cost"], "change": m_rec["total_cost"] - bench_none["total_cost"],
                     "pct_change": 100 * (m_rec["total_cost"] - bench_none["total_cost"]) / bench_none["total_cost"]},
    "vs_flag_all": {"cost": bench_all["total_cost"], "change": m_rec["total_cost"] - bench_all["total_cost"],
                    "pct_change": 100 * (m_rec["total_cost"] - bench_all["total_cost"]) / bench_all["total_cost"]},
    "same_model_at_0.50": {"TP": m_rec05["TP"], "FN": m_rec05["FN"], "FP": m_rec05["FP"], "cost": m_rec05["total_cost"]},
    "threshold_effect_on_test": {"flagged_at_0.50": m_rec05["TP"] + m_rec05["FP"], "flagged_at_selected": m_rec["TP"] + m_rec["FP"],
                                 "additional_inspections": (m_rec["TP"] + m_rec["FP"]) - (m_rec05["TP"] + m_rec05["FP"]),
                                 "additional_faults_caught": m_rec["TP"] - m_rec05["TP"], "additional_false_alarms": m_rec["FP"] - m_rec05["FP"],
                                 "cost_change": m_rec["total_cost"] - m_rec05["total_cost"],
                                 "pct_change": 100 * (m_rec["total_cost"] - m_rec05["total_cost"]) / m_rec05["total_cost"]},
    "precision": m_rec["precision"], "recall": m_rec["recall"], "average_precision": m_rec["average_precision"], "accuracy": m_rec["accuracy"],
}
assert headline["faults_caught"] + headline["faults_missed"] == 375
assert headline["total_cost"] == 10 * headline["unnecessary_inspections"] + 500 * headline["faults_missed"]
save_json(headline, OUT / "headline_results.json")
print(json.dumps(headline, indent=1))
print(f"\nOn the 16,000 test records the recommended model caught {headline['faults_caught']} of 375 APS faults, "
      f"missed {headline['faults_missed']}, and triggered {headline['unnecessary_inspections']:,} unnecessary inspections. "
      f"Total cost {headline['total_cost']:,} units vs {bench_none['total_cost']:,} for flagging nothing "
      f"({headline['vs_flag_none']['pct_change']:.1f}%).")
te_ = headline["threshold_effect_on_test"]
print(f"Moving from 0.50 to the selected threshold raised flagged records from {te_['flagged_at_0.50']} to "
      f"{te_['flagged_at_selected']}: {te_['additional_inspections']} additional inspections, of which "
      f"{te_['additional_faults_caught']} were additional APS faults caught and {te_['additional_false_alarms']} were "
      f"additional false alarms; cost changed by {te_['cost_change']:,} units.")
assert te_["additional_inspections"] == te_["additional_faults_caught"] + te_["additional_false_alarms"]
assert -te_["cost_change"] == 500 * te_["additional_faults_caught"] - 10 * te_["additional_false_alarms"]

# %%
# ---- Environment record ----
env = {"python": platform.python_version(), "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__,
       "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__, "cpu_count": os.cpu_count()}
save_json(env, OUT / "environment.json"); print(env)
