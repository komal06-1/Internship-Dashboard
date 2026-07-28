"""
dashboard.py
------------
Run with:  streamlit run dashboard.py

Live Streamlit dashboard for the "Google Customer Revenue Prediction"
college presentation. Runs the full pipeline (synthetic data generation
-> JSON flattening -> rolling window aggregation -> undersampling ->
classification -> regression) in the browser and visualizes each stage.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import run_pipeline

st.set_page_config(page_title="GStore Revenue Prediction", layout="wide", page_icon="📈")

# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------
st.sidebar.title("⚙️ Pipeline Controls")
n_visits = st.sidebar.slider("Raw visits to simulate", 5_000, 60_000, 25_000, step=5_000)
seed = st.sidebar.number_input("Random seed", value=42, step=1)
negative_ratio = st.sidebar.slider("Non-purchase : purchase ratio (undersampling)", 2, 20, 8)
run_button = st.sidebar.button("🔁 Re-run pipeline", use_container_width=True)




@st.cache_data(show_spinner=False)
def cached_pipeline(n_visits, seed, negative_ratio):
    result = run_pipeline(n_visits=n_visits, seed=seed, negative_ratio=negative_ratio)
    return result


if run_button:
    cached_pipeline.clear()

with st.spinner("Generating synthetic data and training models..."):
    result = cached_pipeline(n_visits, seed, negative_ratio)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("📈 Google Merchandise Store (GStore) — Customer Revenue Prediction")
st.caption(
    "Two-stage pipeline: classify whether a customer will purchase, then "
    "predict revenue for the customers predicted to buy. Based on the "
    "Kaggle competition *ga-customer-revenue-prediction*."
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw visits simulated", f"{result.stats['n_raw_visits']:,}")
c2.metric("Unique customers", f"{result.stats['n_unique_customers']:,}")
c3.metric("Rows after rolling windows", f"{result.stats['n_windowed_rows']:,}")
c4.metric("Purchase rate (windowed)", f"{result.stats['windowed_purchase_rate']*100:.2f}%")
c5.metric("Rows after undersampling", f"{result.stats['n_modeling_rows']:,}")

tabs = st.tabs(["🗂 Data & Pipeline", "🎯 Classification", "💰 Regression", "🔑 Feature Importance", "📝 Insights"])

# ----------------------------------------------------------------------
# Tab 1: Data & Pipeline
# ----------------------------------------------------------------------
with tabs[0]:
    st.subheader("1. Raw data (JSON-nested, same schema as the real export)")
    st.dataframe(result.raw_visits.head(5), use_container_width=True)
    with st.expander("Show flattened columns (after json_normalize)"):
        st.dataframe(result.flattened.head(5), use_container_width=True)

    st.subheader("2. Rolling window aggregation")
    st.markdown(
        "A single 5.5-month window only captures a handful of transactions "
        "(purchases are rare). Sliding a 5.5-month window across the full "
        "timeline in 1-month steps (13 windows, Aug'16 → Jan'18) and "
        "aggregating visits to the customer level within each window "
        "multiplies the number of training examples without inventing data."
    )
    window_counts = result.windowed.groupby("window_id")["purchased"].agg(["size", "sum"]).reset_index()
    window_counts.columns = ["Window #", "Customer-window rows", "Purchases"]
    fig = go.Figure()
    fig.add_bar(x=window_counts["Window #"], y=window_counts["Customer-window rows"], name="Total rows")
    fig.add_bar(x=window_counts["Window #"], y=window_counts["Purchases"], name="Purchases")
    fig.update_layout(barmode="overlay", title="Rows & purchases per rolling window", height=350)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("3. Class imbalance before / after undersampling")
    col1, col2 = st.columns(2)
    with col1:
        vc = result.windowed["purchased"].value_counts().rename({0: "No purchase", 1: "Purchase"})
        st.plotly_chart(px.pie(values=vc.values, names=vc.index, title="Before undersampling", hole=0.4),
                         use_container_width=True)
    with col2:
        vc2 = result.modeling_set["purchased"].value_counts().rename({0: "No purchase", 1: "Purchase"})
        st.plotly_chart(px.pie(values=vc2.values, names=vc2.index, title="After undersampling", hole=0.4),
                         use_container_width=True)

# ----------------------------------------------------------------------
# Tab 2: Classification
# ----------------------------------------------------------------------
with tabs[1]:
    st.subheader("Stage 1 — Will the customer purchase?")
    st.markdown("Optimized for **recall**, since missing a real buyer is costlier than a false positive.")
    st.dataframe(
        result.classification_metrics.style.format({"Accuracy": "{:.2%}", "Recall": "{:.2%}"}),
        use_container_width=True,
    )
    melted = result.classification_metrics.melt(id_vars="Model", value_vars=["Accuracy", "Recall"],
                                                  var_name="Metric", value_name="Score")
    fig = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group",
                 title="Classifier comparison", range_y=[0, 1])
    st.plotly_chart(fig, use_container_width=True)
    st.success(f"Best classifier this run: **{result.stats['best_classifier']}**")

# ----------------------------------------------------------------------
# Tab 3: Regression
# ----------------------------------------------------------------------
with tabs[2]:
    st.subheader("Stage 2 — How much revenue, for predicted purchasers?")
    st.markdown("Trained only on customers who actually purchased; evaluated on customers the Stage-1 model predicted would purchase.")
    st.dataframe(
        result.regression_metrics.style.format({"RMSE (Train)": "{:.3f}", "RMSE (Test)": "{:.3f}"}),
        use_container_width=True,
    )
    fig = px.bar(result.regression_metrics, x="Model", y=["RMSE (Train)", "RMSE (Test)"],
                 barmode="group", title="Regressor comparison (lower RMSE is better)")
    st.plotly_chart(fig, use_container_width=True)
    st.success(f"Best regressor this run: **{result.stats['best_regressor']}**")

    st.subheader("Actual vs. predicted log-revenue")
    if len(result.reg_predictions):
        fig2 = px.scatter(result.reg_predictions, x="actual_log_revenue", y="predicted_log_revenue",
                           opacity=0.6, title="Predicted purchasers in the test set")
        max_v = float(np.nanmax([result.reg_predictions["actual_log_revenue"].max(),
                                  result.reg_predictions["predicted_log_revenue"].max()])) if len(result.reg_predictions) else 1
        fig2.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No predicted purchasers in this run's test split — try increasing raw visits or lowering the undersampling ratio.")

# ----------------------------------------------------------------------
# Tab 4: Feature Importance
# ----------------------------------------------------------------------
with tabs[3]:
    st.subheader("What drives revenue? (XGBoost regressor feature importances)")
    top_n = st.slider("Show top N features", 5, min(30, len(result.feature_importance)), 15)
    fi = result.feature_importance.head(top_n).iloc[::-1]
    fig = px.bar(fi, x="importance", y="feature", orientation="h", title="Feature importance")
    fig.update_layout(height=max(350, top_n * 25))
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------
# Tab 5: Insights
# ----------------------------------------------------------------------
with tabs[4]:
    st.subheader("Key findings")
    top_features = ", ".join(result.feature_importance.head(4)["feature"].tolist())
    st.markdown(f"""
- **Two-stage modeling beats a single regressor.** Because purchases are rare
  (~{result.stats['windowed_purchase_rate']*100:.1f}% of customer-windows here), predicting revenue directly
  is dominated by zeros. Splitting into *"will they buy?"* (classification) and
  *"how much, given they buy?"* (regression) lets each model specialize.
- **Recall matters more than accuracy for Stage 1.** A trivial "never purchase"
  classifier already looks accurate on this imbalanced data — recall is what
  actually measures whether real buyers are being caught.
- **Top predictive features this run:** {top_features}. In the original project
  these were engagement signals (hits, pageviews, time on site, new-visitor
  status) — the same pattern shows up here because the synthetic data is
  generated with a hidden "engagement" variable driving both behavior and
  purchases, just like real GA data tends to behave in practice.
- **Business takeaway:** high-engagement browsing before purchase suggests
  either genuine comparison-shopping or friction in the site's path to
  checkout — worth a UX audit — while new visitors who convert immediately
  are prime candidates for early promotional targeting.
""")
    st.info(
        "This dashboard uses synthetic data built to mirror the real dataset's "
        "structure and imbalance for a fast, reproducible, in-class demo. "
        "The original project's actual results (on the real 24GB dataset) are "
        "summarized in the accompanying report/README."
    )
