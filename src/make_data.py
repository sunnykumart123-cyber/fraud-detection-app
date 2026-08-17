"""
make_data.py
------------
Get the fraud dataset. Two paths:

1. Try to download the real ULB "Credit Card Fraud Detection" CSV from a public
   mirror (schema: Time, V1..V28, Amount, Class).
2. If that fails (no auth / offline / mirror down), SYNTHESIZE a dataset with the
   SAME schema and a realistic, HONEST structure:
       - ~200k transactions, ~0.3% fraud (heavy class imbalance)
       - a real `Time` axis (seconds) so we can do time-based splits
       - injected TEMPORAL DRIFT: the fraud signal shifts over time, so a random
         split would leak future information and overstate performance.

The synthetic data is deliberately "separable but noisy" so the model lands in a
believable F1 range instead of a suspicious 0.99.

Output: data/creditcard.csv  (+ prints which path was used)
"""

import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUT_CSV = os.path.join(DATA_DIR, "creditcard.csv")

# A couple of commonly-used public mirrors of the ULB dataset. These change over
# time; if none work we fall back to synthetic and say so plainly.
MIRRORS = [
    "https://media.githubusercontent.com/media/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
    "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
]

N_ROWS = 200_000
FRAUD_RATE = 0.003          # ~0.3% positives -> strong imbalance
N_V = 28                    # V1..V28, to mirror the real schema
SEED = 42


def try_download() -> bool:
    """Return True if a real dataset was downloaded and looks valid."""
    import urllib.request
    for url in MIRRORS:
        try:
            print(f"[make_data] trying mirror: {url}")
            urllib.request.urlretrieve(url, OUT_CSV)
            df = pd.read_csv(OUT_CSV, nrows=5)
            cols = set(df.columns)
            if {"Time", "Amount", "Class"}.issubset(cols) and any(c.startswith("V") for c in cols):
                # sanity check full file size
                full = pd.read_csv(OUT_CSV)
                if len(full) > 1000 and full["Class"].nunique() == 2:
                    print(f"[make_data] downloaded REAL dataset: {full.shape}, "
                          f"fraud rate={full['Class'].mean():.4%}")
                    return True
        except Exception as e:
            print(f"[make_data] mirror failed: {e}")
    return False


def synthesize() -> pd.DataFrame:
    """
    Build a synthetic dataset with the real schema and injected temporal drift.

    Design:
      - `Time` spans ~2 days in seconds, sorted.
      - 28 latent features V1..V28 ~ N(0,1) for legit transactions.
      - Fraud transactions get a mean SHIFT along a "fraud direction" whose
        orientation ROTATES with time (drift): the informative features early in
        the window differ from those late in the window.
      - Amount is log-normal; fraud skews to slightly higher amounts.
      - Labels are generated from a logistic model on the (drifting) signal so the
        classes overlap -> non-trivial, believable F1.
    """
    rng = np.random.default_rng(SEED)
    n = N_ROWS

    # Time axis: 0 .. ~2 days, sorted ascending.
    time = np.sort(rng.uniform(0, 2 * 24 * 3600, size=n))
    t_frac = (time - time.min()) / (time.max() - time.min())   # 0..1 progress

    # Base latent features (legit-like).
    V = rng.standard_normal((n, N_V))

    # ---- Temporal drift: fraud "direction" rotates over the window ----------
    # Early fraud loads on features 0..4; late fraud loads on features 10..14.
    early_dir = np.zeros(N_V); early_dir[0:5] = [1.6, -1.4, 1.2, -1.0, 0.9]
    late_dir = np.zeros(N_V); late_dir[10:15] = [1.5, -1.3, 1.1, -1.2, 1.0]

    # Per-row fraud direction = smooth blend from early to late.
    # shape (n, N_V)
    w = t_frac[:, None]
    fraud_dir = (1 - w) * early_dir[None, :] + w * late_dir[None, :]
    fraud_dir /= np.linalg.norm(fraud_dir, axis=1, keepdims=True)

    # Latent fraud "score": projection onto the (drifting) fraud direction + noise.
    proj = np.einsum("ij,ij->i", V, fraud_dir)

    # Amount: log-normal. We'll also let higher amounts slightly raise fraud odds.
    amount = np.round(rng.lognormal(mean=3.0, sigma=1.1, size=n), 2)
    amount = np.clip(amount, 0.0, 25000.0)
    amt_z = (np.log1p(amount) - np.log1p(amount).mean()) / np.log1p(amount).std()

    # Logistic model for fraud probability, calibrated to hit ~FRAUD_RATE.
    logit = 2.4 * proj + 0.35 * amt_z
    # Solve intercept so mean(sigmoid) ~= FRAUD_RATE.
    from scipy.special import expit
    target = FRAUD_RATE
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expit(logit + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    intercept = (lo + hi) / 2
    p = expit(logit + intercept)
    y = (rng.uniform(size=n) < p).astype(int)

    # Push the fraud signal a bit further INTO the observed features so a tree
    # model can find it (frauds shift along their own drifting direction).
    shift = (y[:, None]) * fraud_dir * rng.uniform(1.2, 2.2, size=(n, 1))
    V = V + shift

    cols = {f"V{i+1}": V[:, i] for i in range(N_V)}
    df = pd.DataFrame({"Time": time, **cols, "Amount": amount, "Class": y})
    df = df.sort_values("Time").reset_index(drop=True)
    print(f"[make_data] SYNTHETIC dataset: {df.shape}, fraud rate={df['Class'].mean():.4%}")
    return df


def already_have_valid_csv() -> bool:
    """True if data/creditcard.csv already exists and looks valid (skip re-download)."""
    if not os.path.exists(OUT_CSV):
        return False
    try:
        head = pd.read_csv(OUT_CSV, nrows=5)
        cols = set(head.columns)
        return {"Time", "Amount", "Class"}.issubset(cols) and any(c.startswith("V") for c in cols)
    except Exception:
        return False


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # If a valid CSV is already present, reuse it (no 150 MB re-download).
    # Set FORCE_REFRESH=1 to override.
    if already_have_valid_csv() and os.environ.get("FORCE_REFRESH", "0") != "1":
        src = "unknown"
        src_file = os.path.join(DATA_DIR, "SOURCE.txt")
        if os.path.exists(src_file):
            src = open(src_file).read().strip()
        print(f"[make_data] reusing existing {OUT_CSV} (source={src}); "
              f"set FORCE_REFRESH=1 to re-fetch")
        return

    used_real = False
    # Allow forcing synthetic with an env var, otherwise try the download first.
    if os.environ.get("FORCE_SYNTHETIC", "0") != "1":
        try:
            used_real = try_download()
        except Exception as e:
            print(f"[make_data] download path errored: {e}")
            used_real = False

    if not used_real:
        df = synthesize()
        df.to_csv(OUT_CSV, index=False)

    # Write a small provenance file so the README/app can state honestly which
    # data was used.
    with open(os.path.join(DATA_DIR, "SOURCE.txt"), "w") as f:
        f.write("REAL_ULB_DOWNLOAD\n" if used_real else "SYNTHETIC_WITH_TEMPORAL_DRIFT\n")
    print(f"[make_data] wrote {OUT_CSV}")
    print(f"[make_data] source = {'REAL' if used_real else 'SYNTHETIC'}")


if __name__ == "__main__":
    sys.exit(main())
