# %% [markdown]
# # Follow-up 1 — Audit of the archived official-test result, and its uncertainty
#
# **Stage:** follow-up, 24 Nov 2026 (after the original run was frozen and the test results were known).
# **Inputs (read-only):** the archived run in `archive/original_run_2026-11-24/` and the original dataset ZIP.
# **Rule:** nothing here selects a model, threshold or feature. The frozen thresholds and saved test scores are used
# exactly as archived.
#
# Part A reconstructs every archived official-test row from the saved scores and the labels in the original test CSV.
# Part B corrects the description of the threshold change (additional *inspections* vs additional *false alarms*).
# Part C estimates uncertainty with a paired, class-stratified bootstrap and binomial intervals.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
try:
    get_ipython()  # noqa: F821
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    sys.path.insert(0, str((Path.cwd() / "src").resolve()))
import aps_common as C

OUT = C.ROOT / "outputs" / "followup"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
A_OUT = C.ARCHIVE / "outputs"
BOOT_SEED, B = 20261124, 10_000

def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")

frozen = json.loads((A_OUT / "frozen_choices.json").read_text())
arch_test = pd.read_csv(A_OUT / "tables" / "final_test_comparison.csv")
arch_head = json.loads((A_OUT / "headline_results.json").read_text())
scores = pd.read_csv(A_OUT / "tables" / "test_scores_final_models.csv.gz")
print("Archived frozen HGB threshold:", repr(frozen["models"]["hist_gradient_boosting"]["threshold"]))
print("Archived frozen LR threshold :", repr(frozen["models"]["logistic_regression"]["threshold"]))

# %% [markdown]
# ## A. Reconstruct the archived official-test comparison
# Checks: (1) saved label column equals `class == "pos"` from the original test CSV, row by row (row order);
# (2) positive class is `pos` = 1; (3) threshold rule is *flag if score ≥ t* (and whether `>` would differ);
# (4) confusion counts sum to 16,000 and TP + FN = 375; (5) cost = 10 × FP + 500 × FN;
# (6) every archived test row's confusion counts and cost are reproduced exactly (average precision is compared
# with a tolerance, see below); (7) the archived scores were stored to 6 significant figures,
# so we check that no test score is close enough to a threshold for that rounding to change a decision.

# %%
test_raw = C.load_split("test")
y_csv = (test_raw["class"] == "pos").astype(int).to_numpy()
y = scores["y"].to_numpy()
audit = {}
audit["rows"] = len(y)
audit["labels_identical_row_by_row"] = bool(np.array_equal(y, y_csv))
audit["positives_in_csv"] = int(y_csv.sum()); audit["class_values_in_csv"] = sorted(test_raw["class"].unique().tolist())
assert audit["labels_identical_row_by_row"] and audit["positives_in_csv"] == 375 and len(y) == 16000

col = {"logistic_regression": ("logistic_regression_selected", "logistic_regression_alt"),
       "hist_gradient_boosting": ("hist_gradient_boosting_selected", "hist_gradient_boosting_alt")}
rows, near = [], []
def recon(label, s, t):
    flag = s >= t
    m = C.metrics(y, flag, s)
    m_strict = C.metrics(y, s > t)
    assert m["TP"] + m["FP"] + m["FN"] + m["TN"] == 16000 and m["TP"] + m["FN"] == 375
    assert m["total_cost"] == 10 * m["FP"] + 500 * m["FN"]
    rel_gap = np.min(np.abs(s - t) / t)
    within_rounding = int((np.abs(s - t) <= 5e-6 * np.maximum(np.abs(s), t)).sum())  # 6 s.f. => rel. error <= 5e-6
    near.append({"model": label, "threshold": t, "min_relative_gap_score_to_threshold": rel_gap,
                 "scores_within_6sf_rounding_of_threshold": within_rounding,
                 "ge_and_gt_rules_agree": m["total_cost"] == m_strict["total_cost"]})
    m.update({"model": label, "threshold": t}); rows.append(m)

for algo, short in [("logistic_regression", "LR"), ("hist_gradient_boosting", "HGB")]:
    fz = frozen["models"][algo]; sel, alt = col[algo]
    recon(f"{short} selected ({fz['config']}) @0.50", scores[sel].to_numpy(), 0.5)
    recon(f"{short} selected ({fz['config']}) @validation threshold", scores[sel].to_numpy(), fz["threshold"])
    recon(f"{short} Q1 alternative ({fz['alt_config']}) @its validation threshold", scores[alt].to_numpy(), fz["alt_threshold"])
recon_df = pd.DataFrame(rows)
near_df = pd.DataFrame(near)

# compare with the archived table, row by row on exact integers
mismatch, ap_diff = [], []
for _, r in recon_df.iterrows():
    a = arch_test[arch_test.model == r.model]
    assert len(a) == 1, r.model
    a = a.iloc[0]
    for k in ["TP", "FP", "FN", "TN", "total_cost"]:
        if int(a[k]) != int(r[k]):
            mismatch.append((r.model, k, int(a[k]), int(r[k])))
    # Average precision depends on score *ties*; 6-s.f. rounding of the saved scores can create ties that the
    # full-precision scores did not have, so AP is compared with a tolerance and the difference is recorded.
    ap_diff.append({"model": r.model, "archived_AP_full_precision_scores": a["average_precision"],
                    "AP_from_saved_6sf_scores": r["average_precision"],
                    "abs_difference": abs(a["average_precision"] - r["average_precision"])})
audit["archived_rows_reproduced"] = len(recon_df)
audit["mismatches"] = mismatch
audit["benchmarks"] = {"flag_none": C.metrics(y, np.zeros(16000, bool)), "flag_all": C.metrics(y, np.ones(16000, bool))}
assert audit["benchmarks"]["flag_none"]["total_cost"] == 187500 and audit["benchmarks"]["flag_all"]["total_cost"] == 156250
assert not mismatch, mismatch
ap_diff = pd.DataFrame(ap_diff); ap_diff.to_csv(OUT / "audit_average_precision_rounding.csv", index=False, float_format="%.17g")
audit["max_abs_AP_difference_due_to_6sf_rounding"] = float(ap_diff.abs_difference.max())
assert audit["max_abs_AP_difference_due_to_6sf_rounding"] < 1e-4
print(ap_diff.to_string(index=False))
assert (near_df.scores_within_6sf_rounding_of_threshold == 0).all() and near_df.ge_and_gt_rules_agree.all()

# full-precision metrics table (rounding only for display)
recon_df.to_csv(OUT / "audit_test_reconstruction_full_precision.csv", index=False, float_format="%.17g")
near_df.to_csv(OUT / "audit_threshold_precision_check.csv", index=False, float_format="%.17g")
jdump(audit, OUT / "audit_summary.json")
pd.set_option("display.width", 220)
print(recon_df[["model", "threshold", "TP", "FP", "FN", "TN", "flagged", "total_cost", "precision", "recall"]].round(4).to_string(index=False))
print(near_df.to_string(index=False))
print("All archived test rows reproduced exactly from saved scores and original labels; no mismatches.")

# %% [markdown]
# ## B. Corrected threshold comparison (same fitted boosting model, same test scores)
# The selected value 0.00048074320353861 is a **model score cut-off** chosen on validation scores; a record is
# flagged when its boosting score is at or above it. It is not a probability: score calibration was not evaluated.
# The 1.96 % figure below is a separate, theoretical break-even probability under the challenge costs,
# 10 ÷ (500 + 10); it applies only to a calibrated probability of an APS fault.
# The original run reported "525 extra inspections" when moving from 0.50 to the selected threshold. 525 is the
# number of additional **false alarms**. The number of additional **inspections** (flagged records) is 605.

# %%
t_sel = frozen["models"]["hist_gradient_boosting"]["threshold"]
s_hgb = scores["hist_gradient_boosting_selected"].to_numpy()
m05, mt = C.metrics(y, s_hgb >= 0.5, s_hgb), C.metrics(y, s_hgb >= t_sel, s_hgb)
thr = {
    "threshold_default": 0.5, "threshold_selected": t_sel,
    "flagged_at_default": m05["flagged"], "flagged_at_selected": mt["flagged"],
    "additional_inspections": mt["flagged"] - m05["flagged"],
    "additional_faults_caught": mt["TP"] - m05["TP"],
    "additional_false_alarms": mt["FP"] - m05["FP"],
    "faults_missed_default": m05["FN"], "faults_missed_selected": mt["FN"],
    "cost_default": m05["total_cost"], "cost_selected": mt["total_cost"],
    "cost_saving": m05["total_cost"] - mt["total_cost"],
    "saving_from_fewer_misses": 500 * (m05["FN"] - mt["FN"]),
    "cost_of_additional_false_alarms": 10 * (mt["FP"] - m05["FP"]),
    "share_of_records_inspected_selected": mt["flagged"] / 16000,
    "share_of_records_inspected_default": m05["flagged"] / 16000,
    "alerts_that_were_APS_faults_selected": mt["TP"], "precision_selected": mt["precision"],
    "precision_of_the_additional_inspections": (mt["TP"] - m05["TP"]) / (mt["flagged"] - m05["flagged"]),
    "threshold_selected_type": "boosting model score cut-off (validation-selected); not a calibrated probability",
    "break_even_fault_probability_for_an_inspection": C.COST_FP / (C.COST_FP + C.COST_FN),
    "break_even_note": ("theoretical break-even under the challenge costs, 10 / (500 + 10); it would apply to a calibrated "
                        "probability of an APS fault. Score calibration was not evaluated in this project, so it is "
                        "compared only with observed fault rates, not with the score cut-off."),
    "observed_fault_rate_among_additional_inspections": (mt["TP"] - m05["TP"]) / (mt["flagged"] - m05["flagged"]),
    "inspections_per_fault_caught_selected": mt["flagged"] / mt["TP"],
}
assert thr["additional_inspections"] == thr["additional_faults_caught"] + thr["additional_false_alarms"]
assert thr["cost_saving"] == thr["saving_from_fewer_misses"] - thr["cost_of_additional_false_alarms"]
assert (thr["flagged_at_default"], thr["flagged_at_selected"], thr["additional_inspections"],
        thr["additional_faults_caught"], thr["additional_false_alarms"], thr["cost_saving"]) == (305, 910, 605, 80, 525, 34750)
assert (mt["TP"], mt["FN"], mt["FP"], mt["TN"], mt["total_cost"]) == (370, 5, 540, 15085, 7900)

# Same correction on the archived validation (pooled out-of-fold) scores
oof = pd.read_csv(A_OUT / "tables" / "oof_scores_all_configs.csv.gz")
cfg = frozen["models"]["hist_gradient_boosting"]["config"]
v05, vt = C.metrics(oof["y"], oof[cfg] >= 0.5), C.metrics(oof["y"], oof[cfg] >= t_sel)
thr["validation_pooled_oof"] = {"flagged_at_default": v05["flagged"], "flagged_at_selected": vt["flagged"],
                                "additional_inspections": vt["flagged"] - v05["flagged"],
                                "additional_faults_caught": vt["TP"] - v05["TP"], "additional_false_alarms": vt["FP"] - v05["FP"],
                                "cost_default": v05["total_cost"], "cost_selected": vt["total_cost"],
                                "cost_saving": v05["total_cost"] - vt["total_cost"]}
# Threshold rule check: recompute the frozen thresholds from the archived (6 s.f.) OOF scores
for algo in ("logistic_regression", "hist_gradient_boosting"):
    fz = frozen["models"][algo]
    t_re, c_re = C.best_threshold(oof["y"], oof[fz["config"]])
    thr.setdefault("threshold_recomputed_from_archived_oof", {})[algo] = {
        "archived_threshold": fz["threshold"], "recomputed": t_re, "archived_cost": fz["pooled_oof_cost_at_threshold"],
        "recomputed_cost": c_re, "relative_difference": abs(t_re - fz["threshold"]) / fz["threshold"]}
    assert c_re == fz["pooled_oof_cost_at_threshold"]
jdump(thr, OUT / "threshold_change_corrected.json")
print(json.dumps({k: v for k, v in thr.items() if not isinstance(v, dict)}, indent=1))
print(json.dumps(thr["validation_pooled_oof"], indent=1))
print(json.dumps(thr["threshold_recomputed_from_archived_oof"], indent=1))

# %% [markdown]
# ## C. Uncertainty: paired, class-stratified bootstrap over the 16,000 test records
# * Each replicate resamples the 375 `pos` records with replacement *within* the positives and the 15,625 `neg`
#   records within the negatives (stratified). This holds the number of faults (375) and the class mix (2.34 %)
#   fixed, so the intervals describe sampling variation of *which* records were drawn, not variation in fault
#   prevalence. An unstratified version is reported as a sensitivity check.
# * Paired: in each replicate both models are scored on exactly the same resampled records, so the saving
#   reflects record-level differences, not two independent draws.
# * Frozen scores and score cut-offs are used unchanged. 10,000 replicates, seed 20261124, percentile intervals.
# * The resulting intervals describe resampling variation of this official test set only. They do not describe
#   retraining variability, a different fleet or fault prevalence, or money.
# * Miss counts: the replicate minimum and maximum are reported separately from the central 95% interval.

# %%
t_lr = frozen["models"]["logistic_regression"]["threshold"]
s_lr = scores["logistic_regression_selected"].to_numpy()
f_hgb, f_lr = s_hgb >= t_sel, s_lr >= t_lr
# per-record cost contributions (cost is additive over records)
c_hgb = np.where(y == 1, 500 * ~f_hgb, 10 * f_hgb).astype(float)
c_lr = np.where(y == 1, 500 * ~f_lr, 10 * f_lr).astype(float)
assert c_hgb.sum() == 7900 and c_lr.sum() == 14850
pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

def bootstrap(stratified, seed):
    rng = np.random.default_rng(seed)
    out = {"hgb_cost": np.empty(B), "lr_cost": np.empty(B), "hgb_recall": np.empty(B), "hgb_fn": np.empty(B)}
    for b0 in range(0, B, 500):
        nb = min(500, B - b0)
        if stratified:
            ip = rng.choice(pos_idx, size=(nb, len(pos_idx)), replace=True)
            ineg = rng.choice(neg_idx, size=(nb, len(neg_idx)), replace=True)
            idx = np.concatenate([ip, ineg], axis=1)
        else:
            idx = rng.integers(0, len(y), size=(nb, len(y)))
        yb = y[idx]
        out["hgb_cost"][b0:b0 + nb] = c_hgb[idx].sum(1)
        out["lr_cost"][b0:b0 + nb] = c_lr[idx].sum(1)
        tp = (f_hgb[idx] & (yb == 1)).sum(1); npos = yb.sum(1)
        out["hgb_recall"][b0:b0 + nb] = tp / npos
        out["hgb_fn"][b0:b0 + nb] = npos - tp
    out["saving"] = out["lr_cost"] - out["hgb_cost"]
    return out

bs = bootstrap(True, BOOT_SEED)
bu = bootstrap(False, BOOT_SEED + 1)
pd.DataFrame(bs).to_csv(OUT / "bootstrap_replicates_stratified.csv.gz", index=False)

def ci(a): return np.percentile(a, [2.5, 97.5])

def wilson(k, n, z=stats.norm.ppf(0.975)):
    p = k / n; d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h

k, n = int(mt["TP"]), 375
w_lo, w_hi = wilson(k, n)
cp_lo, cp_hi = stats.beta.ppf(0.025, k, n - k + 1), stats.beta.ppf(0.975, k + 1, n - k)
fn_ci = ci(bs["hgb_fn"])
fn_min, fn_max = int(bs["hgb_fn"].min()), int(bs["hgb_fn"].max())
STRAT = ("paired class-stratified bootstrap on frozen test predictions; 10,000 replicates; seed 20261124; "
         "percentile interval; 375 pos / 15,625 neg held fixed in every replicate")
LR_VS_HGB = ("Saving of selected boosting (score cut-off 0.00048) over selected logistic regression "
             "(C=0.1 log1p, score cut-off 0.0287) on the official test set: logistic cost minus boosting cost")
table = pd.DataFrame([
    {"quantity": "Boosting total challenge cost, official test set (16,000 records)", "point_estimate": 7900,
     "ci95_low": ci(bs["hgb_cost"])[0], "ci95_high": ci(bs["hgb_cost"])[1], "units": "challenge cost units", "method": STRAT,
     "interpretation": "Central 95% of replicate costs. Driven mainly by the missed-fault count (500 units each)."},
    {"quantity": "Boosting missed APS faults, official test set", "point_estimate": int(mt["FN"]),
     "ci95_low": fn_ci[0], "ci95_high": fn_ci[1], "units": "number of APS faults missed (of 375)", "method": STRAT,
     "interpretation": (f"Across {B:,} stratified bootstrap replicates the model missed between {fn_min} and {fn_max} APS faults; "
                        f"the central 95% of replicate miss counts lay between {fn_ci[0]:.0f} and {fn_ci[1]:.0f}; "
                        f"on the actual official test set it missed {int(mt['FN'])}.")},
    {"quantity": "Boosting APS recall, official test set", "point_estimate": k / n, "ci95_low": w_lo, "ci95_high": w_hi,
     "units": "proportion of the 375 APS faults flagged", "method": "Wilson score interval for 370 of 375",
     "interpretation": "Primary recall interval; suitable near 100 % where the normal approximation fails."},
    {"quantity": "Boosting APS recall, official test set (exact check)", "point_estimate": k / n, "ci95_low": cp_lo, "ci95_high": cp_hi,
     "units": "proportion of the 375 APS faults flagged", "method": "Clopper-Pearson exact binomial interval for 370 of 375",
     "interpretation": "More conservative cross-check of the Wilson interval."},
    {"quantity": "Boosting APS recall, official test set (bootstrap)", "point_estimate": k / n,
     "ci95_low": ci(bs["hgb_recall"])[0], "ci95_high": ci(bs["hgb_recall"])[1],
     "units": "proportion of the 375 APS faults flagged", "method": STRAT,
     "interpretation": "Coarse because only 5 misses; shown for consistency only."},
    {"quantity": LR_VS_HGB, "point_estimate": 14850 - 7900, "ci95_low": ci(bs["saving"])[0], "ci95_high": ci(bs["saving"])[1],
     "units": "challenge cost units (positive = boosting cheaper)", "method": STRAT + "; both models scored on the same resampled records",
     "interpretation": (f"Replicates with saving <= 0: {int((bs['saving'] <= 0).sum())} of {B:,}; "
                        f"replicate range {bs['saving'].min():,.0f} to {bs['saving'].max():,.0f}.")},
    {"quantity": "Boosting total challenge cost, official test set (unstratified sensitivity)", "point_estimate": 7900,
     "ci95_low": ci(bu["hgb_cost"])[0], "ci95_high": ci(bu["hgb_cost"])[1], "units": "challenge cost units",
     "method": "paired unstratified bootstrap on frozen test predictions; 10,000 replicates; seed 20261125; percentile interval",
     "interpretation": "Lets the number of faults in each replicate vary."},
    {"quantity": LR_VS_HGB + " (unstratified sensitivity)", "point_estimate": 6950, "ci95_low": ci(bu["saving"])[0], "ci95_high": ci(bu["saving"])[1],
     "units": "challenge cost units (positive = boosting cheaper)",
     "method": "paired unstratified bootstrap on frozen test predictions; 10,000 replicates; seed 20261125; percentile interval",
     "interpretation": f"Replicates with saving <= 0: {int((bu['saving'] <= 0).sum())} of {B:,}."},
])
table.to_csv(OUT / "uncertainty_table.csv", index=False, float_format="%.6g")
unc = {"bootstrap_seed_stratified": BOOT_SEED, "bootstrap_seed_unstratified": BOOT_SEED + 1, "replicates": B,
       "stratified_by_true_class": True, "uses_frozen_test_predictions_and_score_cutoffs": True,
       "class_counts_held_fixed": {"pos": 375, "neg": 15625},
       "hgb_cost_ci": ci(bs["hgb_cost"]).tolist(), "hgb_cost_replicate_min_max": [float(bs["hgb_cost"].min()), float(bs["hgb_cost"].max())],
       "hgb_fn_observed_on_test": int(mt["FN"]), "hgb_fn_central_95pct": fn_ci.tolist(), "hgb_fn_replicate_min_max": [fn_min, fn_max],
       "saving_comparator": LR_VS_HGB,
       "saving_ci": ci(bs["saving"]).tolist(), "saving_replicate_min_max": [float(bs["saving"].min()), float(bs["saving"].max())],
       "saving_replicates_le_0": int((bs["saving"] <= 0).sum()), "saving_ci_crosses_zero": bool(ci(bs["saving"])[0] <= 0),
       "recall_wilson": [w_lo, w_hi], "recall_clopper_pearson": [cp_lo, cp_hi], "recall_bootstrap": ci(bs["hgb_recall"]).tolist(),
       "unstratified_hgb_cost_ci": ci(bu["hgb_cost"]).tolist(), "unstratified_saving_ci": ci(bu["saving"]).tolist(),
       "unstratified_saving_replicates_le_0": int((bu["saving"] <= 0).sum())}
assert (fn_min, fn_max) == (0, 14) and tuple(fn_ci) == (1.0, 10.0)
print(f"Across {B:,} stratified bootstrap replicates, the model missed between {fn_min} and {fn_max} APS faults. "
      f"The central 95% of replicate miss counts lay between {fn_ci[0]:.0f} and {fn_ci[1]:.0f}. "
      f"On the actual official test set, the model missed {int(mt['FN'])} faults.")
jdump(unc, OUT / "uncertainty_summary.json")
with pd.option_context("display.max_colwidth", 70):
    print(table.drop(columns=["method"]).round(4).to_string(index=False))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
ax.hist(bs["hgb_cost"], bins=np.arange(bs["hgb_cost"].min() - 250, bs["hgb_cost"].max() + 500, 500), color="#eb6834")
for v in ci(bs["hgb_cost"]): ax.axvline(v, color="#52514e", ls="--", lw=1)
ax.set_xlabel("Boosting total cost on resampled test set"); ax.set_ylabel("Replicates")
ax.set_title("Boosting total cost (observed 7,900)")
ax = axes[1]
ax.hist(bs["saving"], bins=60, color="#2a78d6")
for v in ci(bs["saving"]): ax.axvline(v, color="#52514e", ls="--", lw=1)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("Selected logistic cost minus selected boosting cost (paired)")
ax.set_title("Boosting vs selected logistic regression (observed saving 6,950)")
fig.suptitle("Official test set, frozen predictions: paired class-stratified bootstrap, 10,000 replicates (dashed = central 95%)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "figures" / "F1_bootstrap_cost_and_saving.png", dpi=150); plt.show()
