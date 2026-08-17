"""
leakage_check.py
----------------
Honesty audit. The senior's bullet claims 0.92 F1. We test how much of a high F1
is an artifact of an IMPROPER (random) train/test split versus an honest
time-based split.

Fraud data drifts over time. A random split scatters future-distributed
transactions into the training set, so the model effectively "sees the future"
and the test F1 is optimistically biased. The honest evaluation trains on the past
and tests on the future (time-based split).

We train the SAME LightGBM+SMOTE pipeline under both splits and print the F1 gap.
Output: reports/leakage_check.txt
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "..", "data", "creditcard.csv")
REPORTS = os.path.join(HERE, "..", "reports")
SEED = 42


def fit_eval(X_tr, y_tr, X_te, y_te):
    n_pos = int(y_tr.sum())
    sm = SMOTE(random_state=SEED, k_neighbors=min(5, max(1, n_pos - 1)))
    X_res, y_res = sm.fit_resample(X_tr, y_tr)
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=SEED, n_jobs=-1, verbose=-1)
    clf.fit(X_res, y_res)
    s = clf.predict_proba(X_te)[:, 1]
    f1_05 = f1_score(y_te, (s >= 0.5).astype(int), zero_division=0)
    p, r, _ = precision_recall_curve(y_te, s)
    f1_opt = float(np.nanmax(2 * p * r / (p + r + 1e-12)))
    return f1_05, f1_opt, float(average_precision_score(y_te, s))


def main():
    os.makedirs(REPORTS, exist_ok=True)
    df = pd.read_csv(DATA_CSV)
    feats = [c for c in df.columns if c not in ("Class", "Time")]

    # Honest: time-based split (train on past, test on future).
    d = df.sort_values("Time").reset_index(drop=True)
    i = int(len(d) * 0.85)
    t_f1_05, t_f1_opt, t_ap = fit_eval(d.iloc[:i][feats], d.iloc[:i]["Class"].values,
                                       d.iloc[i:][feats], d.iloc[i:]["Class"].values)

    # Leaky: random stratified split.
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[feats], df["Class"].values, test_size=0.15, random_state=SEED,
        stratify=df["Class"].values)
    r_f1_05, r_f1_opt, r_ap = fit_eval(X_tr, y_tr, X_te, y_te)

    lines = [
        "LEAKAGE SELF-CHECK (senior's bullet claims 0.92 F1)",
        "=" * 52,
        f"{'split':<16}{'F1@0.5':>10}{'F1-optimal':>13}{'PR-AUC':>10}",
        f"{'TIME (honest)':<16}{t_f1_05:>10.3f}{t_f1_opt:>13.3f}{t_ap:>10.3f}",
        f"{'RANDOM (leaky)':<16}{r_f1_05:>10.3f}{r_f1_opt:>13.3f}{r_ap:>10.3f}",
        "",
        f"F1 inflation from random split (@F1-optimal): "
        f"+{(r_f1_opt - t_f1_opt):.3f}  ({100*(r_f1_opt-t_f1_opt)/t_f1_opt:+.1f}%)",
        "",
        "Interpretation: a random split leaks temporally-drifted patterns into",
        "training and inflates F1. The honest time-based F1 is the number to trust.",
        "A claimed 0.92 is consistent with random-splitting (and/or applying SMOTE",
        "before the split), not with an honest temporal evaluation.",
    ]
    out = "\n".join(lines)
    with open(os.path.join(REPORTS, "leakage_check.txt"), "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
