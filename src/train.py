"""
train.py
--------
End-to-end modeling pipeline. Every concept from the resume bullet lives here:

  time-based split  -> respects temporal drift, prevents leakage
  SMOTE (train only) -> fixes class imbalance without contaminating val/test
  LightGBM           -> gradient-boosted trees, the classifier
  cost threshold     -> pick the decision threshold that minimizes dollar cost
  F1 / PR-AUC        -> honest performance metrics
  SHAP               -> explain which features drive fraud predictions

Outputs:
  models/lgbm.pkl, models/threshold.json, models/feature_list.json
  reports/metrics.json, reports/confusion.png, reports/cost_curve.png,
  reports/shap_importance.png
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (f1_score, precision_score, recall_score,
                             average_precision_score, confusion_matrix,
                             precision_recall_curve)
from imblearn.over_sampling import SMOTE
import lightgbm as lgb

from costs import (best_threshold, total_cost, approve_all_cost,
                   amount_dependent_cost, C_FP)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "..", "data", "creditcard.csv")
MODELS = os.path.join(HERE, "..", "models")
REPORTS = os.path.join(HERE, "..", "reports")
SEED = 42


def time_split(df, train_frac=0.70, val_frac=0.15):
    """Chronological split. NO shuffle: train is the past, test is the future.

    Why: fraud patterns drift over time. A random split would let the model peek
    at future-distributed rows during training and would overstate performance.
    Time-based splitting mimics production (train on history, score new txns).
    """
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    i_tr = int(n * train_frac)
    i_va = int(n * (train_frac + val_frac))
    return df.iloc[:i_tr], df.iloc[i_tr:i_va], df.iloc[i_va:]


def main():
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(DATA_CSV)
    features = [c for c in df.columns if c not in ("Class",)]
    # We keep Time out of the model features (it's an index for splitting, not a
    # predictive feature) but keep Amount (predictive + needed for cost).
    model_features = [c for c in features if c != "Time"]

    train, val, test = time_split(df)
    print(f"[train] sizes  train={len(train):,}  val={len(val):,}  test={len(test):,}")
    print(f"[train] fraud rate  train={train.Class.mean():.4%}  "
          f"val={val.Class.mean():.4%}  test={test.Class.mean():.4%}")

    X_tr, y_tr = train[model_features], train["Class"].values
    X_va, y_va = val[model_features], val["Class"].values
    X_te, y_te = test[model_features], test["Class"].values

    # ---- SMOTE on TRAIN ONLY -------------------------------------------------
    # Synthesize minority (fraud) samples by interpolating between a fraud point
    # and one of its k nearest fraud neighbours. Never applied to val/test, or we
    # would leak synthetic structure into evaluation.
    n_pos = int(y_tr.sum())
    if n_pos >= 6:
        sm = SMOTE(random_state=SEED, k_neighbors=min(5, n_pos - 1))
        X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)
        print(f"[train] after SMOTE  n={len(y_tr_res):,}  fraud rate={y_tr_res.mean():.2%}")
    else:
        X_tr_res, y_tr_res = X_tr, y_tr
        print("[train] too few positives for SMOTE; skipping")

    # ---- LightGBM ------------------------------------------------------------
    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_tr_res, y_tr_res)

    # ---- Scores --------------------------------------------------------------
    s_va = clf.predict_proba(X_va)[:, 1]
    s_te = clf.predict_proba(X_te)[:, 1]

    amt_va = val["Amount"].values
    amt_te = test["Amount"].values

    # ---- Threshold selection on VALIDATION (two objectives) ------------------
    # (a) COST-optimal global threshold: minimize dollar cost.
    t_cost, cost_va_star, grid, grid_costs = best_threshold(y_va, s_va, amt_va, C_FP)
    # (b) F1-optimal global threshold: maximize F1 (different objective!).
    p_va, r_va, th_va = precision_recall_curve(y_va, s_va)
    f1_va = 2 * p_va * r_va / (p_va + r_va + 1e-12)
    t_f1 = float(th_va[int(np.nanargmax(f1_va[:-1]))])  # th has len-1 vs p/r
    print(f"[train] cost-optimal threshold t_cost={t_cost:.4f}  "
          f"F1-optimal threshold t_f1={t_f1:.4f} (both tuned on validation)")

    # ---- Evaluate on TEST ----------------------------------------------------
    def metrics_at(t):
        pred = (s_te >= t).astype(int)
        return dict(
            threshold=float(t),
            f1=float(f1_score(y_te, pred, zero_division=0)),
            precision=float(precision_score(y_te, pred, zero_division=0)),
            recall=float(recall_score(y_te, pred, zero_division=0)),
            cost=total_cost(y_te, s_te, amt_te, t, C_FP),
            confusion=confusion_matrix(y_te, pred).tolist(),
        )

    m_default = metrics_at(0.5)         # cost-blind default
    m_cost = metrics_at(t_cost)         # global cost-optimal
    m_f1 = metrics_at(t_f1)             # F1-optimal
    pr_auc = float(average_precision_score(y_te, s_te))
    cost_approve_all = approve_all_cost(y_te, amt_te)
    # Amount-dependent Bayes decision rule (per-transaction threshold).
    cost_amtdep, _ = amount_dependent_cost(y_te, s_te, amt_te, C_FP)

    def reduction(base, new):
        return float(100.0 * (base - new) / base) if base > 0 else 0.0

    # Best cost policy among the model-based options.
    cost_best = min(m_default["cost"], m_cost["cost"], cost_amtdep)

    results = {
        "data_source": open(os.path.join(HERE, "..", "data", "SOURCE.txt")).read().strip()
            if os.path.exists(os.path.join(HERE, "..", "data", "SOURCE.txt")) else "unknown",
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "fraud_rate_test": float(y_te.mean()),
        "pr_auc": pr_auc,
        "C_FP": C_FP,
        "thresholds": {"cost_optimal": t_cost, "f1_optimal": t_f1},
        "at_default_0.5": m_default,
        "at_cost_optimal": m_cost,
        "at_f1_optimal": m_f1,
        "cost_policies": {
            "approve_all": cost_approve_all,
            "default_0.5": m_default["cost"],
            "global_cost_optimal": m_cost["cost"],
            "amount_dependent_bayes": cost_amtdep,
        },
        "cost_reduction_pct": {
            "best_vs_approve_all": reduction(cost_approve_all, cost_best),
            "cost_optimal_vs_default_0.5": reduction(m_default["cost"], m_cost["cost"]),
            "amount_dependent_vs_default_0.5": reduction(m_default["cost"], cost_amtdep),
        },
        "headline": {
            "F1_time_split_at_f1_optimal": m_f1["f1"],
            "F1_time_split_at_0.5": m_default["f1"],
            "cost_reduction_vs_no_model_pct": reduction(cost_approve_all, cost_best),
        },
    }
    # keep a reference used by figures/app below
    t_star, m_star = t_cost, m_cost

    with open(os.path.join(REPORTS, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- Persist model + threshold + feature list ----------------------------
    joblib.dump(clf, os.path.join(MODELS, "lgbm.pkl"))
    with open(os.path.join(MODELS, "threshold.json"), "w") as f:
        json.dump({"threshold": t_cost, "f1_optimal_threshold": t_f1,
                   "C_FP": C_FP}, f, indent=2)
    with open(os.path.join(MODELS, "feature_list.json"), "w") as f:
        json.dump(model_features, f, indent=2)

    # ---- Confusion matrix figure (at t*) ------------------------------------
    cm = np.array(m_star["confusion"])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["pred legit", "pred fraud"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true legit", "true fraud"])
    ax.set_title(f"Confusion @ t*={t_star:.3f}")
    fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "confusion.png"), dpi=110)
    plt.close(fig)

    # ---- Cost curve ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(grid, grid_costs, color="#4c72b0")
    ax.axvline(t_star, color="#c44e52", ls="--", label=f"t*={t_star:.3f}")
    ax.axvline(0.5, color="gray", ls=":", label="default 0.5")
    ax.set_xlabel("threshold"); ax.set_ylabel("total cost ($) on validation")
    ax.set_title("Cost vs threshold"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "cost_curve.png"), dpi=110)
    plt.close(fig)

    # ---- SHAP explanation ----------------------------------------------------
    try:
        import shap
        sample = X_te.sample(min(2000, len(X_te)), random_state=SEED)
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(sample)
        # LightGBM binary can return a list [class0, class1]; take positive class.
        if isinstance(sv, list):
            sv = sv[1]
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:15]
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.barh([model_features[i] for i in order][::-1],
                mean_abs[order][::-1], color="#55a868")
        ax.set_xlabel("mean |SHAP value|"); ax.set_title("Global feature importance (SHAP)")
        fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "shap_importance.png"), dpi=110)
        plt.close(fig)
        top = [{"feature": model_features[i], "mean_abs_shap": float(mean_abs[i])}
               for i in order]
        with open(os.path.join(REPORTS, "shap_top_features.json"), "w") as f:
            json.dump(top, f, indent=2)
        print("[train] SHAP importance written")
    except Exception as e:
        print(f"[train] SHAP step skipped ({e})")

    # ---- Console summary -----------------------------------------------------
    print("\n===== RESULTS (test set, time-based split) =====")
    print(f"data source        : {results['data_source']}")
    print(f"F1 @0.5            : {m_default['f1']:.3f}")
    print(f"F1 @F1-opt(t={t_f1:.3f}): {m_f1['f1']:.3f}   (prec={m_f1['precision']:.3f} rec={m_f1['recall']:.3f})")
    print(f"PR-AUC             : {pr_auc:.3f}")
    print("--- dollar cost by decision policy ---")
    print(f"approve-all (no model) : ${cost_approve_all:,.0f}")
    print(f"default 0.5            : ${m_default['cost']:,.0f}")
    print(f"global cost-optimal    : ${m_cost['cost']:,.0f}  (t*={t_cost:.3f})")
    print(f"amount-dependent Bayes : ${cost_amtdep:,.0f}")
    print(f"==> cost reduction vs no-model (best policy): "
          f"{results['cost_reduction_pct']['best_vs_approve_all']:.1f}%")
    print(f"==> cost-optimal vs default-0.5            : "
          f"{results['cost_reduction_pct']['cost_optimal_vs_default_0.5']:.1f}%")
    print("metrics.json written.")


if __name__ == "__main__":
    main()
