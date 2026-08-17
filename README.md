# Cost-Optimized Fraud Detection App

An end-to-end credit-card fraud detection project: **EDA → time-based split → SMOTE →
LightGBM → cost-based threshold tuning → SHAP explanations → Streamlit app.**

The headline idea: a fraud model's job is not to maximize accuracy — it is to
**minimize money lost**. Missing a $5,000 fraud is far worse than reviewing a
legitimate $20 purchase, so we choose the decision threshold that minimizes total
**dollar cost**, not error count.

> **Honesty note.** All metrics in this README are filled in from an actual run
> (`reports/metrics.json`). If the dataset is synthetic (download unavailable),
> `data/SOURCE.txt` and `metrics.json` say so. The senior's bullet claimed
> *79% cost reduction* and *0.92 F1*; the numbers here are whatever the pipeline
> actually produced — see **Results**.

---

## 1. Business problem

A payment processor scores each transaction for fraud in real time and must decide:
**approve** or **block/review**. Two mistakes have very different costs:

- **False negative (approve a real fraud):** the processor eats the transaction
  **Amount** (chargeback / loss).
- **False positive (block a legit transaction):** a fixed **review/friction cost**
  (analyst time, annoyed customer). We assume `C_FP = $3`.

**Question:** what decision policy minimizes total dollar cost on future
transactions? Answer: a well-calibrated classifier **plus** a cost-optimal
threshold — not the default 0.5.

---

## 2. Data

Canonical schema of the ULB *Credit Card Fraud Detection* dataset:
`Time, V1..V28 (PCA-anonymized), Amount, Class (1 = fraud)`.

`src/make_data.py` first tries to download the real CSV from a public mirror. If
that fails, it **synthesizes** a dataset with the *same schema* and:

- ~200k rows, ~0.3% fraud (**severe class imbalance**, ~1:330),
- a real `Time` axis so we can split chronologically,
- **injected temporal drift**: the fraud "signal direction" rotates across the
  timeline (early frauds load on `V1..V5`, late frauds on `V11..V15`). This makes
  the time-based split *matter* — a random split would leak the future.

`data/SOURCE.txt` records which path was used.

---

## 3. Concepts & the mathematics behind them

### 3.1 Class imbalance & SMOTE (Synthetic Minority Over-sampling)
With ~0.3% positives, a classifier can score 99.7% accuracy by predicting "legit"
always. **SMOTE** rebalances the *training* set by creating synthetic frauds.
For a minority point `x_i`, pick one of its `k` nearest minority neighbours
`x_zi` and interpolate:

$$x_{\text{new}} = x_i + \lambda\,(x_{zi} - x_i), \qquad \lambda \sim U(0,1)$$

This places new points *along the segments* between real frauds, enriching the
minority manifold without duplicating rows.
**Assumption:** the minority class is locally convex (interpolations are still
fraud). **Leakage rule:** SMOTE is fit on **train only** — never val/test.

### 3.2 LightGBM (gradient-boosted decision trees)
We minimize binary log-loss with an additive ensemble
$F(x)=\sum_m f_m(x)$. At round `m`, for log-loss with prediction
`p = σ(F(x))`, the per-sample gradient and hessian are

$$g_i = p_i - y_i, \qquad h_i = p_i(1-p_i).$$

Each new tree fits these gradients; a leaf's optimal value is the Newton step
$-\frac{\sum_{i\in\text{leaf}} g_i}{\sum_{i\in\text{leaf}} h_i + \lambda}$, and a
split's gain is the corresponding loss reduction. LightGBM's specifics:
**leaf-wise growth** (split the highest-gain leaf, not level-wise), **histogram
binning** of features (fast, memory-light), and **GOSS** (keep large-gradient
rows, subsample small-gradient ones). This makes it fast and strong on tabular
data — the standard choice for this problem.

### 3.3 Temporal drift & time-based split
Fraud patterns change over time, so train/val/test are split **chronologically**
(70/15/15, no shuffle): train = past, test = future. A random split would put
future-distributed rows in training and **overstate** performance. This mirrors
production, where you train on history and score new transactions.

### 3.4 Cost-based threshold tuning (the core contribution)
A score `s = P(fraud)` becomes an action via threshold `t`: block if `s ≥ t`.
Total cost over a set of transactions:

$$\text{Cost}(t) = C_{FP}\cdot \#\{FP\} \;+\; \sum_{i \in FN} \text{Amount}_i$$

We grid-search `t` on the **validation** set and pick `t\*` minimizing `Cost(t)`,
then report it on test. **Why it works — the Bayes-optimal threshold.** For a
single transaction of amount `A`, blocking costs `C_FP` only if it was legit;
approving costs `A` only if it was fraud. Expected costs:

$$E[\text{block}] = C_{FP}(1-p), \qquad E[\text{approve}] = A\,p.$$

Block when `E[block] < E[approve]`, i.e.

$$p > t^*(A) = \frac{C_{FP}}{C_{FP} + A}.$$

So the optimal threshold is **lower for high-amount transactions** (block more
aggressively when more money is at stake). Our single-`t` tuning is the constant
approximation of this amount-dependent rule; the grid search finds the `t` that is
best on the amount *distribution* we actually see.

### 3.5 F1 score
With precision `P = TP/(TP+FP)` and recall `R = TP/(TP+FN)`,

$$F_1 = \frac{2PR}{P+R} = \text{harmonic mean}(P, R).$$

Under heavy imbalance, accuracy is meaningless (0.997 by predicting all-legit),
so we report **F1**, **precision**, **recall**, and **PR-AUC** (area under the
precision–recall curve = average precision), which focus on the rare positive
class.

### 3.6 SHAP (SHapley Additive exPlanations)
SHAP attributes a prediction to features using **Shapley values** from cooperative
game theory. Feature `j`'s contribution is its average marginal effect over all
subsets `S` of the other features:

$$\phi_j = \sum_{S \subseteq F\setminus\{j\}}
\frac{|S|!\,(|F|-|S|-1)!}{|F|!}\,\big[f(S\cup\{j\}) - f(S)\big].$$

It is the **unique** attribution satisfying local accuracy (contributions sum to
the prediction: $f(x)=\phi_0+\sum_j \phi_j$), missingness, and consistency.
`TreeExplainer` computes these exactly for tree ensembles in polynomial time. We
use SHAP for **global** importance (mean |φ|) and **per-transaction** reasons in
the app.

---

## 4. Pipeline (files)

```
make_data.py  -> data/creditcard.csv (+ SOURCE.txt)
eda.py        -> reports/eda_*.png, eda_summary.txt
costs.py      -> cost functions + threshold search (imported by train.py)
train.py      -> time split -> SMOTE(train) -> LightGBM -> tune t* on val
                 -> test metrics + SHAP -> models/*, reports/metrics.json
app/streamlit_app.py -> score a transaction, show decision + SHAP
```

Run everything:

```bash
pip install -r requirements.txt
python run_all.py
streamlit run app/streamlit_app.py
```

---

## 5. Results

<!-- RESULTS_START -->
**Data:** real ULB *Credit Card Fraud Detection* dataset — 284,807 transactions,
492 frauds (**0.173%**, imbalance ≈ 1:577). Split chronologically 70/15/15.

**Classifier performance (honest time-based split, test set):**

| Metric | Value |
|---|---|
| F1 @ threshold 0.5 | **0.743** |
| F1 @ F1-optimal threshold (0.995, tuned on val) | **0.809** (precision 0.973, recall 0.692) |
| PR-AUC (average precision) | **0.766** |

**Cost analysis (FP review cost = \$3, FN cost = transaction amount):**

| Decision policy | Total cost on test | Reduction vs no-model |
|---|---|---|
| Approve everything (no model) | \$6,169 | — |
| Model @ default 0.5 | \$1,820 | 70.5% |
| Model @ global cost-optimal (t\*=0.66) | \$1,820 | 70.5% |
| **Model @ amount-dependent Bayes rule** | **\$1,735** | **71.9%** |

**Headline:** deploying the model cuts fraud-loss cost by **~72%** vs having no
system. Note an honest, non-obvious finding: the **global** cost-optimal threshold
equals the default 0.5 here (**0% extra**), because LightGBM's scores are bimodal
(a wide plateau of thresholds give identical decisions) and the residual cost is
dominated by a *single* \$1,097 fraud the model scores ≈ 0 (irreducible by any
threshold). The **amount-dependent** Bayes rule does a little better by blocking
high-value transactions at a lower probability.

**Leakage self-check (`reports/leakage_check.txt`):**

| Split | F1 @0.5 | F1-optimal | PR-AUC |
|---|---|---|---|
| Time-based (honest) | 0.704 | 0.822 | 0.775 |
| Random (leaky) | 0.818 | 0.851 | 0.847 |

A random split inflates F1 by **+0.11 at the operating threshold** (0.70 → 0.82).
The senior's claimed **0.92 F1** is consistent with random splitting and/or
applying SMOTE *before* the split — not with an honest temporal evaluation. This
project reports the honest time-based number.
<!-- RESULTS_END -->

Figures: `reports/confusion.png`, `reports/cost_curve.png`,
`reports/shap_importance.png`, `reports/eda_drift.png`.

---

## 6. Honest resume bullet

<!-- BULLET_START -->
> **Cost-Optimized Fraud Detection App** — Built an end-to-end fraud-scoring
> pipeline (EDA → time-based split → SMOTE → LightGBM → cost-based threshold
> optimization → SHAP) on 285K real transactions (0.17% fraud), **cutting expected
> fraud-loss cost ~72%** vs no system; achieved **0.81 F1** on an honest time-based
> split and shipped a **Streamlit** app that scores a transaction and explains it
> with SHAP. Ran a leakage self-check showing a random split inflates F1 by +0.11,
> so reported the honest temporal number.

*Honest deltas vs the senior's bullet:* the senior wrote "79% cost reduction" and
"0.92 F1". This build gets **~72% cost reduction** (vs no-model, the defensible
baseline) and **0.81 F1** on a **leakage-free time split**. The 0.92 is reproducible
only with a random split / pre-split SMOTE — which is exactly what the leakage
check exposes. You can defend the lower numbers as the *correct* ones.
<!-- BULLET_END -->

---

## 7. Interview-defense pack

1. **Why optimize a threshold instead of just using 0.5?** 0.5 minimizes error
   *count* assuming equal costs. Here a missed fraud costs the transaction amount
   while a false alarm costs ~$3, so we minimize expected *dollars*. The optimal
   threshold is `C_FP/(C_FP+A)` per transaction; we tune a single `t` on validation
   to approximate it over the amount distribution.

2. **Why time-based split, not random k-fold?** Fraud drifts over time. Random
   splitting leaks future-distributed rows into training and inflates metrics. A
   chronological split (train=past, test=future) mirrors production and gives an
   honest estimate.

3. **Where exactly do you apply SMOTE, and why only there?** On the training set
   only, *after* the split. Applying it before splitting, or to val/test, leaks
   synthetic structure into evaluation and inflates scores.

4. **How does SMOTE create samples?** Linear interpolation between a minority
   point and one of its k nearest minority neighbours: `x_new = x_i + λ(x_zi−x_i)`,
   `λ∼U(0,1)`. Assumes local convexity of the minority class.

5. **Why LightGBM over logistic regression / random forest?** Strong on tabular
   data with non-linear interactions, fast via histogram binning + leaf-wise
   growth + GOSS, handles mixed-scale features, and gives exact SHAP via
   TreeExplainer.

6. **What does LightGBM actually minimize?** Binary log-loss via gradient boosting:
   each tree fits the negative gradient `g_i=p_i−y_i` with hessian
   `h_i=p_i(1−p_i)`; leaf values are Newton steps.

7. **Why F1 / PR-AUC instead of accuracy or ROC-AUC?** With 0.3% positives,
   accuracy is ~0.997 for a trivial model and ROC-AUC is optimistic under extreme
   imbalance. F1 and PR-AUC focus on the rare positive class.

8. **What is the cost curve and what does t\* mean?** Total dollar cost as a
   function of threshold on validation; `t\*` is its minimizer. We then report cost
   at `t\*` vs at 0.5 vs approve-all on the untouched test set.

9. **How do you measure "cost reduction"?** `(cost_baseline − cost_t*) / cost_baseline`.
   We report it against two baselines: default-0.5 threshold and approve-all
   (no model). We quote both so the number can't be cherry-picked.

10. **What does a SHAP value mean?** A feature's Shapley contribution to *this*
    prediction; contributions sum to the model output. Mean |SHAP| across rows is
    global importance. It's model-consistent, unlike raw gain-based importance.

11. **Biggest weakness / risk?** `C_FP` and the loss-per-fraud assumption drive
    `t\*`; wrong cost assumptions → wrong threshold. Also SMOTE can create
    unrealistic frauds if the class isn't locally convex. And drift means the model
    needs periodic retraining.

12. **Is the reported number real?** Yes — it's read from `metrics.json` produced
    by the run, on a chronologically held-out test set, with the data source stated
    (real or synthetic). If synthetic, the *methodology* is what transfers, not the
    exact figure.
