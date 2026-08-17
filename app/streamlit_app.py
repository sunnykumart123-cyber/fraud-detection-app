"""
streamlit_app.py
----------------
End-to-end fraud-scoring app. Loads the trained LightGBM model + the cost-optimal
threshold, lets you score a transaction, and explains the decision with SHAP.

Run:  streamlit run app/streamlit_app.py
(You must run `python run_all.py` first so the model exists.)
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODELS = os.path.join(ROOT, "models")
DATA_CSV = os.path.join(ROOT, "data", "creditcard.csv")
REPORTS = os.path.join(ROOT, "reports")


@st.cache_resource
def load_artifacts():
    clf = joblib.load(os.path.join(MODELS, "lgbm.pkl"))
    with open(os.path.join(MODELS, "threshold.json")) as f:
        thr = json.load(f)
    with open(os.path.join(MODELS, "feature_list.json")) as f:
        feats = json.load(f)
    return clf, thr, feats


@st.cache_data
def load_examples():
    df = pd.read_csv(DATA_CSV)
    # a few example rows (mix of fraud/legit) to prefill the form
    frauds = df[df.Class == 1].head(3)
    legits = df[df.Class == 0].head(3)
    return pd.concat([legits, frauds]).reset_index(drop=True)


def main():
    st.set_page_config(page_title="Cost-Optimized Fraud Detection", page_icon="💳",
                       layout="wide")
    st.title("💳 Cost-Optimized Fraud Detection")

    if not os.path.exists(os.path.join(MODELS, "lgbm.pkl")):
        st.error("Model not found. Run `python run_all.py` first to train it.")
        st.stop()

    clf, thr, feats = load_artifacts()
    threshold = thr["threshold"]
    examples = load_examples()

    # ---- Sidebar: metrics + how it works ------------------------------------
    with st.sidebar:
        st.header("Model")
        st.write(f"**Cost-optimal threshold t\\*** = `{threshold:.4f}`")
        st.write(f"**FP review cost** = `${thr['C_FP']:.0f}`")
        mpath = os.path.join(REPORTS, "metrics.json")
        if os.path.exists(mpath):
            m = json.load(open(mpath))
            red = m.get("cost_reduction_pct", {})
            f1_opt = m.get("at_f1_optimal", m.get("at_cost_optimal", {})).get("f1", 0.0)
            st.metric("Test F1 (F1-optimal thr)", f"{f1_opt:.3f}")
            st.metric("Cost reduction vs no-model",
                      f"{red.get('best_vs_approve_all', 0.0):.1f}%")
            st.metric("Cost-optimal vs default 0.5",
                      f"{red.get('cost_optimal_vs_default_0.5', 0.0):.1f}%")
            st.caption(f"Data source: {m.get('data_source','?')}")

    # ---- Pick / edit a transaction ------------------------------------------
    st.subheader("1. Choose a transaction to score")
    idx = st.selectbox("Prefill from an example row",
                       options=list(range(len(examples))),
                       format_func=lambda i: f"example #{i} "
                                             f"(true label = {int(examples.loc[i,'Class'])})")
    row = examples.loc[idx]

    cols = st.columns(4)
    values = {}
    for k, feat in enumerate(feats):
        with cols[k % 4]:
            values[feat] = st.number_input(feat, value=float(row[feat]), format="%.4f")

    x = pd.DataFrame([values])[feats]

    # ---- Score --------------------------------------------------------------
    st.subheader("2. Decision")
    score = float(clf.predict_proba(x)[:, 1][0])
    flagged = score >= threshold
    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud probability", f"{score:.3f}")
    c2.metric("Threshold t*", f"{threshold:.3f}")
    c3.metric("Decision", "🚨 BLOCK / REVIEW" if flagged else "✅ APPROVE")

    # ---- Explain with SHAP --------------------------------------------------
    st.subheader("3. Why? (SHAP explanation)")
    try:
        import shap
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(x)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.array(sv).reshape(-1)
        contrib = (pd.DataFrame({"feature": feats, "shap": sv})
                   .assign(abs=lambda d: d["shap"].abs())
                   .sort_values("abs", ascending=False).head(10))
        st.write("Top features pushing this prediction (positive = toward fraud):")
        st.dataframe(contrib[["feature", "shap"]].reset_index(drop=True),
                     use_container_width=True)
        st.bar_chart(contrib.set_index("feature")["shap"])
    except Exception as e:
        st.info(f"SHAP explanation unavailable: {e}")

    # ---- Show global importance if available --------------------------------
    gpath = os.path.join(REPORTS, "shap_importance.png")
    if os.path.exists(gpath):
        st.subheader("Global feature importance")
        st.image(gpath, use_container_width=True)


if __name__ == "__main__":
    main()
