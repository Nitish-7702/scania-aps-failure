"""Shared helpers for the follow-up analyses (added 24 Nov 2026, follow-up stage).

The functions below are copied *verbatim in behaviour* from the original analysis (`src/aps_analysis.py`, Section 3)
so that the follow-up uses exactly the same parsing, cost function, threshold rule and logistic pipeline.
`followup_01_audit_uncertainty.py` checks this equivalence against archived values before using them.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

COST_FP, COST_FN = 10, 500
SEED = 42


def project_root():
    try:
        root = Path(__file__).resolve().parent.parent
    except NameError:
        root = Path.cwd().resolve()
    return root.parent if root.name == "src" else root


ROOT = project_root()
DATA_ZIP = ROOT / "data" / "aps_failure_at_scania_trucks.zip"
ARCHIVE = ROOT / "archive" / "original_run_2026-11-24"


def load_split(split):
    """Read 'train' or 'test' directly from the original ZIP; header located by its 'class,' prefix; only 'na' is missing."""
    name = {"train": "aps_failure_training_set.csv", "test": "aps_failure_test_set.csv"}[split]
    with zipfile.ZipFile(DATA_ZIP) as zf:
        text = zf.read(name).decode("latin-1")
    header_idx = next(i for i, ln in enumerate(text.splitlines()) if ln.startswith("class,"))
    return pd.read_csv(io.StringIO(text), skiprows=header_idx, na_values=["na"], keep_default_na=False)


def confusion(y, flag):
    y = np.asarray(y).astype(bool); flag = np.asarray(flag).astype(bool)
    return int((y & flag).sum()), int((~y & flag).sum()), int((y & ~flag).sum()), int((~y & ~flag).sum())


def metrics(y, flag, scores=None):
    tp, fp, fn, tn = confusion(y, flag)
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    cost = COST_FP * fp + COST_FN * fn
    out = {"n": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "flagged": tp + fp, "total_cost": cost,
           "cost_per_1000": 1000 * cost / n, "precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / n}
    out["average_precision"] = (float(average_precision_score(y, scores))
                                if scores is not None and np.ptp(scores) > 0 else np.nan)
    return out


def best_threshold(y, s):
    """Identical rule to the original project: exhaustive search over distinct scores, flag if score >= t.
    Tie-break: lowest cost, then fewest FN, then highest threshold. Returns (midpoint threshold, cost)."""
    y = np.asarray(y).astype(int); s = np.asarray(s, dtype=float)
    uniq = np.unique(s)[::-1]
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    n_flag = np.searchsorted(-s_sorted, -uniq, side="right")
    tp = np.concatenate([[0], np.cumsum(y_sorted)])[n_flag]
    fp = n_flag - tp
    P = y.sum(); fn = P - tp
    cost = COST_FP * fp + COST_FN * fn
    cost = np.concatenate([[COST_FN * P], cost]); fn_all = np.concatenate([[P], fn])
    cut = np.concatenate([[np.inf], uniq])
    best = np.flatnonzero(cost == cost.min())
    best = best[fn_all[best] == fn_all[best].min()]
    i = best.min()
    if np.isinf(cut[i]):
        return float(np.nextafter(uniq[0], np.inf)), int(cost[i])
    lower = uniq[i] if i < len(uniq) else 0.0
    return float((cut[i] + lower) / 2), int(cost[i])


def make_lr(C=0.1, log_transform=True, add_indicator=False):
    """Original selected logistic pipeline (log1p -> median imputation -> standardisation -> L2 logistic, lbfgs).
    add_indicator=True is the follow-up experimental arm: SimpleImputer appends one binary column per predictor
    that had at least one missing value in the *fitting* data (scikit-learn's 'missing-only' behaviour)."""
    steps = []
    if log_transform:
        steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    steps += [("impute", SimpleImputer(strategy="median", add_indicator=add_indicator)),
              ("scale", StandardScaler()),
              ("clf", LogisticRegression(C=C, solver="lbfgs", max_iter=3000))]
    return Pipeline(steps)
