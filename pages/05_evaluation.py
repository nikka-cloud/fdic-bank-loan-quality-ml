"""Frozen held-out test results and explicit post-hoc diagnostics."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_shared import heading, section, chart, actual_scores, test_observations, csv_data
from ml_core import TARGET, deterioration_stats

heading("Evaluate the evidence", "05 / PERFORMANCE & RISK",
        "Compare the frozen methods on the same held-out 2025 bank-quarter outcomes.")
metrics = actual_scores()
observations = test_observations()
if metrics is None or observations is None:
    st.error("This section requires the saved Notebook 03 evaluation CSVs in app_data/.")
    st.stop()
# This is a fixed, two-row research result—not an editable table.
metrics_display = metrics[["method", "MAE", "RMSE", "R2"]].copy()
for label in ("MAE", "RMSE", "R2"):
    metrics_display[label] = metrics_display[label].map(lambda value: f"{value:.4f}")
st.table(metrics_display.set_index("method"))
st.caption("MAE and RMSE are loan-quality percentage-point errors; R² is a dimensionless score, not classification accuracy.")

left, right = st.columns(2, gap="large")
with left:
    section("The metric trade-off")
    metric = st.selectbox("Compare", ["MAE", "RMSE", "R2"])
    fig = px.bar(metrics, x="method", y=metric, color="method",
                 color_discrete_sequence=["#007F7B", "#C08A43"])
    fig.update_layout(showlegend=False)
    chart(fig)
with right:
    section("Do forecasting errors increase across 2025?")
    obs = observations.groupby("target_quarter", as_index=False).agg(
        persistence_MAE=("absolute_error_persistence", "mean"),
        forest_MAE=("absolute_error_best_ml", "mean"))
    long = obs.melt(id_vars="target_quarter", var_name="method", value_name="MAE")
    fig = px.line(long, x="target_quarter", y="MAE", color="method", markers=True,
                  color_discrete_map={"persistence_MAE": "#007F7B", "forest_MAE": "#C08A43"})
    chart(fig)

section("Which bank-quarter outcomes are difficult?", "Risk bands use the ACTUAL future value, and are for after-the-fact diagnosis only—not inputs to live forecasts.")
obs = observations.copy()
obs["outcome_band"] = pd.cut(obs[TARGET], bins=[-np.inf, 1, 3, np.inf],
                             labels=["Below 1%", "1% to below 3%", "3% or above"], right=False)
group = obs.groupby("outcome_band", observed=True).agg(
    count=(TARGET, "size"),
    persistence_MAE=("absolute_error_persistence", "mean"),
    forest_MAE=("absolute_error_best_ml", "mean")).reset_index()
fig = px.bar(group.melt(id_vars=["outcome_band", "count"], var_name="method", value_name="MAE"),
             x="outcome_band", y="MAE", color="method", barmode="group",
             color_discrete_map={"persistence_MAE": "#007F7B", "forest_MAE": "#C08A43"},
             labels={"outcome_band": "Actual next-quarter ratio", "MAE": "Mean absolute error (pp)"})
chart(fig)
group_display = group.copy()
for label in ("persistence_MAE", "forest_MAE"):
    group_display[label] = group_display[label].map(lambda value: f"{value:.4f}")
st.table(group_display.set_index("outcome_band"))

with st.expander("Inspect actual versus predicted ratios"):
    sample = observations.sample(n=min(3500, len(observations)), random_state=42)
    choice = st.radio("Method", ["Persistence", "Best ML"], horizontal=True)
    pred = "prediction_persistence" if choice == "Persistence" else "prediction_best_ml"
    fig = px.scatter(sample, x=TARGET, y=pred, opacity=.35,
                     labels={TARGET: "Actual future ratio (%)", pred: "Predicted future ratio (%)"},
                     color_discrete_sequence=["#007F7B" if choice == "Persistence" else "#C08A43"])
    fig.update_xaxes(range=[0, 10]); fig.update_yaxes(range=[0, 10])
    fig.add_shape(type="line", x0=0, y0=0, x1=10, y1=10,
                  line=dict(dash="dash", color="#10253A"))
    chart(fig)

st.divider()
section("Sudden deterioration: a cautionary result", "A one-percentage-point jump in the noncurrent ratio is not equivalent to predicting that a bank will fail.")
threshold = st.select_slider("Deterioration threshold (percentage points)",
                             options=[0.5, 1.0, 2.0], value=1.0)
left, right = st.columns(2)
for col, title, prediction in (
    (left, "Persistence", "prediction_persistence"),
    (right, "Random Forest", "prediction_best_ml"),
):
    values = deterioration_stats(observations, prediction, threshold)
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.metric("Actual deterioration events", f"{values['actual_events']:,}")
            st.metric("Predicted deterioration flags", f"{values['flagged_events']:,}")
            st.metric("Correctly flagged events", f"{values['true_positives']:,}")
            st.metric("False alarms", f"{values['false_positives']:,}")
            st.metric("Recall of actual events", f"{values['event_recall']:.2%}")
            if title == "Persistence":
                st.caption(
                    "Persistence always predicts no change, so it cannot flag any "
                    "increase under this event definition. Its zero recall is a "
                    "mathematical consequence of the benchmark, not a separate "
                    "early-warning experiment."
                )
            else:
                st.caption(
                    "Flags indicate a forecasted increase, not a verified alert. "
                    "Correct flags and false alarms are counted separately. "
                    "This regressor was optimized for MAE, not event detection."
                )

importance = csv_data("fdic_validation_permutation_importance.csv")
if importance is not None:
    section("What the trained Random Forest depended on", "2024 validation permutation importance; a model-dependence measure, NOT a causal effect.")
    fig = px.bar(importance.sort_values("MAE_increase_mean"), x="MAE_increase_mean", y="feature",
                 orientation="h", color_discrete_sequence=["#007F7B"],
                 labels={"MAE_increase_mean": "MAE increase after shuffling (pp)", "feature": "Predictor"})
    chart(fig, 300)

st.info("Interpretation: persistence was the validation-selected recommendation. The trained Random Forest had a very small advantage on 2025 RMSE and R² but higher MAE. We do not reselect or retune models after inspecting the test outcomes.")
