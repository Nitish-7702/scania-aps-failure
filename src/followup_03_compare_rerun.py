# %% [markdown]
# # Follow-up 3 — Fresh refit versus the archived original run
#
# Two different checks, kept separate:
# 1. **Saved-prediction verification** (follow-up 1): the archived 7,900 result is recomputed from the archived scores.
#    No model is trained.
# 2. **Fresh refit** (this comparison): `src/aps_analysis.py` was re-executed from the raw dataset ZIP in a fresh
#    kernel, retraining every model, re-selecting every setting and threshold with the original rules, and writing to
#    `outputs/rerun_original_pipeline/`. Here its choices, thresholds, scores and costs are compared with the archive.
# The archive is never overwritten. If they differed, both would be reported; the lower test cost would not be chosen.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str((Path.cwd() / "src").resolve()))
import aps_common as C

A = C.ARCHIVE / "outputs"
R = C.ROOT / "outputs" / "rerun_original_pipeline"
OUT = C.ROOT / "outputs" / "followup"
assert (R / "frozen_choices.json").exists(), "Run the original pipeline first (python build_notebook.py aps_analysis)"

fa, fr = json.loads((A / "frozen_choices.json").read_text()), json.loads((R / "frozen_choices.json").read_text())
cmp = {"archived_environment": json.loads((A / "environment.json").read_text()),
       "rerun_environment": json.loads((R / "environment.json").read_text()), "models": {}}
for algo in fa["models"]:
    a, r = fa["models"][algo], fr["models"][algo]
    cmp["models"][algo] = {"config_same": a["config"] == r["config"], "params_same": a["params"] == r["params"],
                           "missing_count_same": a["missing_count"] == r["missing_count"],
                           "archived_threshold": a["threshold"], "rerun_threshold": r["threshold"],
                           "threshold_identical": a["threshold"] == r["threshold"],
                           "archived_alt_threshold": a["alt_threshold"], "rerun_alt_threshold": r["alt_threshold"]}

ta = pd.read_csv(A / "tables" / "final_test_comparison.csv"); tr = pd.read_csv(R / "tables" / "final_test_comparison.csv")
m = ta.merge(tr, on="model", suffixes=("_archived", "_rerun"))
assert len(m) == len(ta) == len(tr)
cols = ["TP", "FP", "FN", "TN", "total_cost"]
m["counts_identical"] = np.all([m[f"{c}_archived"] == m[f"{c}_rerun"] for c in cols], axis=0)
m["threshold_abs_difference"] = (m["threshold_archived"] - m["threshold_rerun"]).abs()
m[["model"] + [f"{c}_{s}" for c in cols for s in ("archived", "rerun")] + ["threshold_archived", "threshold_rerun", "counts_identical"]].to_csv(
    OUT / "rerun_vs_archive_test_comparison.csv", index=False, float_format="%.17g")

# Scores: archived (6 s.f.) vs rerun (17 s.f.)
sa = pd.read_csv(A / "tables" / "test_scores_final_models.csv.gz"); sr = pd.read_csv(R / "tables" / "test_scores_final_models.csv.gz")
oa = pd.read_csv(A / "tables" / "oof_scores_all_configs.csv.gz"); orr = pd.read_csv(R / "tables" / "oof_scores_all_configs.csv.gz")
def rel(a, b): return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
cmp["test_scores_max_relative_difference"] = {c: rel(sa[c].to_numpy(), sr[c].to_numpy()) for c in sa.columns if c != "y"}
cmp["oof_scores_max_relative_difference"] = {c: rel(oa[c].to_numpy(), orr[c].to_numpy()) for c in oa.columns if c not in ("y", "fold")}
cmp["test_rows_all_counts_identical"] = bool(m.counts_identical.all())
cmp["cv_grid_identical"] = bool(pd.read_csv(A / "tables" / "cv_grid_results.csv").drop(columns="fit_seconds").equals(
    pd.read_csv(R / "tables" / "cv_grid_results.csv").drop(columns="fit_seconds")))
ha, hr = json.loads((A / "headline_results.json").read_text()), json.loads((R / "headline_results.json").read_text())
cmp["headline_archived"] = {k: ha[k] for k in ["faults_caught", "faults_missed", "unnecessary_inspections", "total_cost", "threshold"]}
cmp["headline_rerun"] = {k: hr[k] for k in ["faults_caught", "faults_missed", "unnecessary_inspections", "total_cost", "threshold"]}
cmp["rerun_threshold_effect_on_test"] = hr["threshold_effect_on_test"]
cmp["max_score_rel_diff_is_within_6sf_rounding"] = bool(max(list(cmp["test_scores_max_relative_difference"].values())
                                                          + list(cmp["oof_scores_max_relative_difference"].values())) <= 5e-6 + 1e-12)
Path(OUT / "rerun_vs_archive.json").write_text(json.dumps(cmp, indent=2))
print(json.dumps({k: v for k, v in cmp.items() if "environment" not in k}, indent=1))
print(m[["model", "total_cost_archived", "total_cost_rerun", "threshold_archived", "threshold_rerun", "counts_identical"]].to_string(index=False))
