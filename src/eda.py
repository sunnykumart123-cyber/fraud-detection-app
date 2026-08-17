"""
eda.py
------
Exploratory Data Analysis. Produces figures in reports/ and a short text summary.
Answers three questions a fraud analyst cares about:
  1. How imbalanced are the classes?
  2. Do fraud and legit transactions differ in Amount?
  3. Is there TEMPORAL DRIFT (does the fraud rate / signal change over time)?
     -> this is the justification for time-based splitting.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(HERE, "..", "data", "creditcard.csv")
REPORTS = os.path.join(HERE, "..", "reports")


def main():
    os.makedirs(REPORTS, exist_ok=True)
    df = pd.read_csv(DATA_CSV)
    lines = []
    lines.append(f"rows={len(df):,}  cols={df.shape[1]}")
    rate = df["Class"].mean()
    lines.append(f"fraud count={int(df['Class'].sum()):,}  fraud rate={rate:.4%}  "
                 f"imbalance ratio=1:{int((1-rate)/rate)}")

    # ---- 1. Class balance ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(4, 3))
    df["Class"].value_counts().sort_index().plot(kind="bar", ax=ax,
                                                 color=["#4c72b0", "#c44e52"])
    ax.set_xticklabels(["legit (0)", "fraud (1)"], rotation=0)
    ax.set_title("Class balance (log scale)")
    ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "eda_class_balance.png"), dpi=110)
    plt.close(fig)

    # ---- 2. Amount distribution by class ------------------------------------
    fig, ax = plt.subplots(figsize=(5, 3))
    for cls, color, label in [(0, "#4c72b0", "legit"), (1, "#c44e52", "fraud")]:
        vals = np.log1p(df.loc[df["Class"] == cls, "Amount"])
        ax.hist(vals, bins=50, density=True, alpha=0.55, color=color, label=label)
    ax.set_xlabel("log(1 + Amount)"); ax.set_ylabel("density")
    ax.set_title("Amount distribution by class"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "eda_amount.png"), dpi=110)
    plt.close(fig)
    lines.append(f"median Amount legit={df.loc[df.Class==0,'Amount'].median():.2f}  "
                 f"fraud={df.loc[df.Class==1,'Amount'].median():.2f}")

    # ---- 3. Temporal drift: fraud rate over time ----------------------------
    df = df.sort_values("Time")
    n_bins = 20
    df["_bin"] = pd.qcut(df["Time"], n_bins, labels=False, duplicates="drop")
    rate_by_bin = df.groupby("_bin")["Class"].mean()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(rate_by_bin.index, rate_by_bin.values, marker="o", color="#c44e52")
    ax.set_xlabel("time bin (chronological)"); ax.set_ylabel("fraud rate")
    ax.set_title("Fraud rate over time (temporal drift check)")
    fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "eda_drift.png"), dpi=110)
    plt.close(fig)

    # A crude drift signal: how much a legit-vs-fraud separating feature's fraud
    # mean moves between first and last third of the timeline.
    third = len(df) // 3
    early = df.iloc[:third]; late = df.iloc[-third:]
    drift_note = []
    for c in ["V1", "V11"]:
        if c in df.columns:
            e = early.loc[early.Class == 1, c].mean()
            l = late.loc[late.Class == 1, c].mean()
            drift_note.append(f"{c}: fraud-mean early={e:.2f} late={l:.2f} (delta={l-e:+.2f})")
    lines += drift_note

    summary = "\n".join(lines)
    with open(os.path.join(REPORTS, "eda_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print("[eda] wrote figures + summary to reports/")
    print(summary)


if __name__ == "__main__":
    main()
