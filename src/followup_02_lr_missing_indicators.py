# %% [markdown]
# # Follow-up 2 — Do per-predictor missingness indicators help logistic regression? (training data only)
#
# **Stage:** follow-up, 24 Nov 2026. Addresses a limitation recorded in the original evidence (section 1.3): median
# imputation removes the "is missing" signal from logistic regression, and indicators were never tested.
#
# **Question.** Does adding one binary missing-value indicator per eligible predictor lower the maintenance cost of
# the selected logistic pipeline, compared with median imputation alone?
#
# **Arms (identical except for one change).**
# * *Baseline*: the original selected pipeline — `log1p` → median imputation → standardisation → L2 logistic
#   regression (C = 0.1, lbfgs, max_iter 3,000); 169 predictors (`cd_000` excluded as in the original); no row-level
#   missing count.
# * *Indicators*: the same pipeline with `SimpleImputer(add_indicator=True)`, which appends one binary column per
#   predictor that has at least one missing value **in the fitting partition**; the indicators are standardised with
#   the other columns. No row-level missing count.
#
# **Nested protocol (new).** Five outer folds identical to the original project's folds (stratified, shuffled,
# seed 42). Inside each outer training partition (48,000 records), five stratified inner folds (seed 42) produce
# inner out-of-fold scores; the cost-minimising threshold is chosen on those inner scores with the original rule;
# the pipeline is then refitted on the whole outer training partition and the threshold is applied, unchanged, to
# the untouched outer fold (12,000 records). The outer fold's labels play no part in fitting or in threshold choice.
#
# **How this differs from the original "cross-fitted" estimate.** The original project produced one set of
# out-of-fold scores (each record scored by a model trained on the other four folds). For outer fold *k* it chose
# the threshold on the pooled out-of-fold scores of the other four folds and applied it to fold *k*'s scores. Fold
# *k*'s records were never used to *choose* its threshold, but fold *k*'s labels did help train the models that
# produced the other folds' scores, and fold *k*'s own scores came from a model trained on 48,000 records while the
# threshold came from scores of four different models. The nested design removes that overlap: everything used to
# fit the model and choose the threshold for fold *k* comes from fold *k*'s training partition only.
#
# The official test set is not read by this script.

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str((Path.cwd() / "src").resolve()))
import aps_common as C

OUT = C.ROOT / "outputs" / "followup"
OUT.mkdir(parents=True, exist_ok=True)
N_OUTER, N_INNER = 5, 5

train = C.load_split("train")
FEATURES = [c for c in train.columns[1:] if c != "cd_000"]   # same 169 predictors as the original
X = train[FEATURES]
y = (train["class"] == "pos").astype(int).to_numpy()
assert X.shape == (60000, 169) and y.sum() == 1000
print("sklearn", sklearn.__version__, "| predictors", X.shape[1])

# Outer folds: regenerate with the original call and check against the archived assignment
outer = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=C.SEED).split(X, y))
fold_id = np.empty(len(y), int)
for k, (_, va) in enumerate(outer):
    fold_id[va] = k
arch_folds = pd.read_csv(C.ARCHIVE / "outputs" / "tables" / "cv_fold_assignment.csv")
assert np.array_equal(arch_folds["fold"].to_numpy(), fold_id) and np.array_equal(arch_folds["y"].to_numpy(), y)
print("Outer folds identical to the archived original fold assignment.")

# %% [markdown]
# ### How indicators behave for a predictor with no missing values in the fitting data
# `SimpleImputer(add_indicator=True)` uses scikit-learn's `MissingIndicator(features="missing-only",
# error_on_new=False)`. A predictor that is complete in the fitting partition gets **no** indicator column. If a
# later record is missing that predictor, the value is filled with the fitted median and no indicator is produced
# (no error is raised), so the model cannot see that missingness. The cell below demonstrates this, then counts how
# many predictors are eligible in each outer fitting partition.

# %%
demo_fit = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [1.0, np.nan, 3.0, 5.0]})
demo_new = pd.DataFrame({"a": [np.nan], "b": [np.nan]})
imp = SimpleImputer(strategy="median", add_indicator=True).fit(demo_fit)
demo = {"fit_columns": list(demo_fit.columns), "indicator_features": imp.indicator_.features_.tolist(),
        "output_names": list(imp.get_feature_names_out()),
        "transform_of_all_missing_row": imp.transform(demo_new).tolist()}
assert demo["output_names"] == ["a", "b", "missingindicator_b"] and demo["transform_of_all_missing_row"] == [[2.5, 3.0, 1.0]]
print(json.dumps(demo, indent=1))
eligible = []
for k, (tr, _) in enumerate(outer):
    miss_tr = X.iloc[tr].isna().any()
    eligible.append({"outer_fold": k, "predictors_with_missing_in_fit": int(miss_tr.sum()),
                     "complete_in_fit": miss_tr.index[~miss_tr].tolist()})
print(pd.DataFrame(eligible).to_string(index=False))

# %%
def fit_predict(arm, Xa, ya, Xb):
    m = C.make_lr(C=0.1, log_transform=True, add_indicator=(arm == "indicators"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m.fit(Xa, ya)
    nconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    n_ind = len(m.named_steps["impute"].indicator_.features_) if arm == "indicators" else 0
    return m.predict_proba(Xb)[:, 1], nconv, int(np.max(m.named_steps["clf"].n_iter_)), n_ind

rows, score_rows = [], []
t0 = time.time()
for arm in ("baseline", "indicators"):
    for k, (tr, va) in enumerate(outer):
        Xtr, ytr = X.iloc[tr], y[tr]
        inner_oof = np.zeros(len(tr)); conv_inner = 0
        inner = StratifiedKFold(N_INNER, shuffle=True, random_state=C.SEED).split(Xtr, ytr)
        for itr, iva in inner:
            s, nconv, _, _ = fit_predict(arm, Xtr.iloc[itr], ytr[itr], Xtr.iloc[iva])
            inner_oof[iva] = s; conv_inner += nconv
        t_k, inner_cost = C.best_threshold(ytr, inner_oof)
        s_out, nconv_outer, n_iter, n_ind = fit_predict(arm, Xtr, ytr, X.iloc[va])
        m = C.metrics(y[va], s_out >= t_k, s_out)
        m05 = C.metrics(y[va], s_out >= 0.5)
        rows.append({"arm": arm, "outer_fold": k, "threshold": t_k, "inner_oof_cost_48000": inner_cost,
                     "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"], "flagged": m["flagged"],
                     "cost": m["total_cost"], "average_precision": m["average_precision"],
                     "cost_at_0.50": m05["total_cost"], "n_indicator_columns": n_ind,
                     "convergence_warnings": conv_inner + nconv_outer, "outer_fit_lbfgs_iterations": n_iter})
        score_rows.append(pd.DataFrame({"row_index": va, "outer_fold": k, "arm": arm, "y": y[va], "score": s_out}))
        print(f"{arm:<10} fold {k}: t={t_k:.6f} cost={m['total_cost']:>6,} FN={m['FN']:>2} FP={m['FP']:>4} "
              f"AP={m['average_precision']:.4f} indicators={n_ind} ({time.time() - t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv(OUT / "lr_indicator_nested_folds.csv", index=False, float_format="%.17g")
pd.concat(score_rows).to_csv(OUT / "lr_indicator_nested_outer_scores.csv.gz", index=False, float_format="%.17g")

# %% [markdown]
# ### Paired comparison (outer folds)

# %%
b = res[res.arm == "baseline"].set_index("outer_fold"); e = res[res.arm == "indicators"].set_index("outer_fold")
paired = pd.DataFrame({"baseline_cost": b.cost, "indicator_cost": e.cost, "difference_indicator_minus_baseline": e.cost - b.cost,
                       "baseline_FN": b.FN, "indicator_FN": e.FN, "baseline_FP": b.FP, "indicator_FP": e.FP,
                       "baseline_flagged": b.flagged, "indicator_flagged": e.flagged,
                       "baseline_threshold": b.threshold, "indicator_threshold": e.threshold,
                       "baseline_AP": b.average_precision, "indicator_AP": e.average_precision})
paired.to_csv(OUT / "lr_indicator_nested_paired.csv", float_format="%.17g")
d = paired.difference_indicator_minus_baseline
summary = {
    "protocol": "nested: 5 outer stratified folds (seed 42, identical to original) x 5 inner stratified folds (seed 42); threshold chosen on inner OOF scores, applied to untouched outer fold",
    "baseline_total_cost": int(b.cost.sum()), "indicator_total_cost": int(e.cost.sum()),
    "total_paired_difference_indicator_minus_baseline": int(d.sum()),
    "relative_change": float(d.sum() / b.cost.sum()),
    "folds_improved": int((d < 0).sum()), "folds_worse": int((d > 0).sum()), "folds_equal": int((d == 0).sum()),
    "per_fold_difference": d.astype(int).tolist(), "mean_fold_difference": float(d.mean()), "sd_fold_difference": float(d.std(ddof=1)),
    "baseline_FN_total": int(b.FN.sum()), "indicator_FN_total": int(e.FN.sum()),
    "baseline_FP_total": int(b.FP.sum()), "indicator_FP_total": int(e.FP.sum()),
    "baseline_flagged_total": int(b.flagged.sum()), "indicator_flagged_total": int(e.flagged.sum()),
    "baseline_mean_AP": float(b.average_precision.mean()), "indicator_mean_AP": float(e.average_precision.mean()),
    "convergence_warnings_total": int(res.convergence_warnings.sum()),
    "indicator_columns_per_outer_fit": e.n_indicator_columns.astype(int).tolist(),
    "runtime_seconds": round(time.time() - t0, 1), "sklearn": sklearn.__version__,
    "decision_rule_stated_in_advance": "keep indicators only if total nested cost is lower AND cost is lower in at least 3 of 5 outer folds",
}
summary["supports_keeping_indicators"] = bool(summary["total_paired_difference_indicator_minus_baseline"] < 0 and summary["folds_improved"] >= 3)
for r in res.itertuples():
    assert r.TP + r.FP + r.FN + r.TN == 12000 and r.TP + r.FN == 200 and r.cost == 10 * r.FP + 500 * r.FN
Path(OUT / "lr_indicator_nested_summary.json").write_text(json.dumps(summary, indent=2))
print(paired.round(5).to_string()); print(json.dumps(summary, indent=1))
