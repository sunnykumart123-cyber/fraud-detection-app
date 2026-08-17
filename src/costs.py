"""
costs.py
--------
The heart of "cost-optimized" fraud detection.

A fraud model outputs P(fraud). To ACT we need a threshold t: if score >= t we
block/flag the transaction, else we approve it. The default t = 0.5 minimizes the
*error count*, but errors are not equally expensive:

    - FALSE NEGATIVE (approve a real fraud): we lose the transaction Amount.
    - FALSE POSITIVE (block a legit transaction): fixed review/friction cost.

So we choose t to minimize TOTAL DOLLAR COST, not error count. This is standard
cost-sensitive learning.

Cost at threshold t over a set of transactions:

    pred = (score >= t)
    cost(t) = C_FP * (#FP)  +  sum(Amount_i  for each FN i)

We sweep t over candidate thresholds and pick the cheapest.
"""

import numpy as np

# Fixed cost of reviewing / declining one legit transaction (analyst time,
# customer friction). Tunable business assumption.
C_FP = 3.0


def total_cost(y_true, scores, amount, threshold, c_fp=C_FP):
    """Total dollar cost of acting at `threshold`.

    y_true : array {0,1}
    scores : array P(fraud) in [0,1]
    amount : array transaction amounts (dollars lost on a missed fraud)
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    amount = np.asarray(amount)

    pred = (scores >= threshold).astype(int)
    fp = (pred == 1) & (y_true == 0)          # blocked a legit txn
    fn = (pred == 0) & (y_true == 1)          # approved a fraud

    cost_fp = c_fp * fp.sum()
    cost_fn = amount[fn].sum()
    return float(cost_fp + cost_fn)


def amount_dependent_cost(y_true, scores, amount, c_fp=C_FP):
    """Bayes-optimal, PER-TRANSACTION decision rule.

    For a transaction of amount A with fraud probability p:
        E[block]   = c_fp * (1 - p)     # only pay review cost if it was legit
        E[approve] = A   * p            # only lose the amount if it was fraud
    Block when E[block] < E[approve], i.e.  p > c_fp / (c_fp + A).
    So high-amount transactions get a LOWER threshold (block more aggressively).

    Returns (cost, predictions). Requires reasonably calibrated `scores`.
    """
    y_true = np.asarray(y_true); scores = np.asarray(scores); amount = np.asarray(amount)
    thr = c_fp / (c_fp + amount)               # per-row threshold
    pred = (scores >= thr).astype(int)
    fp = (pred == 1) & (y_true == 0)
    fn = (pred == 0) & (y_true == 1)
    return float(c_fp * fp.sum() + amount[fn].sum()), pred


def approve_all_cost(y_true, amount):
    """Baseline with NO model: approve everything -> lose every fraud's amount."""
    y_true = np.asarray(y_true)
    amount = np.asarray(amount)
    return float(amount[y_true == 1].sum())


def best_threshold(y_true, scores, amount, c_fp=C_FP, n_grid=1001):
    """Grid-search the cost-minimizing threshold.

    Returns (t_star, cost_star, grid_thresholds, grid_costs).

    We sweep an EVEN linear grid over [0, 1]. A quantile-based grid fails here:
    LightGBM+SMOTE scores are bimodal (piled near 0 and 1), so quantiles barely
    sample the middle/high region where the cost-optimal threshold actually sits.
    A dense linear grid probes every operating point uniformly.
    """
    scores = np.asarray(scores)
    grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, n_grid), [0.5]]))
    costs = np.array([total_cost(y_true, scores, amount, t, c_fp) for t in grid])
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i]), grid, costs
