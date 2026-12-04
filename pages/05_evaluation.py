"""Frozen held-out test results and explicit post-hoc diagnostics."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_shared import ROOT, heading, section, chart, actual_scores, test_observations, csv_data
from supplementary_results import MODEL_COLORS, load_supplementary_results
from ui_refinements import performance_bar
from ml_core import TARGET, deterioration_stats

heading("Evaluate the evidence", "05 / PERFORMANCE & RISK",
        "Compare original and supplementary evaluations on the same 2025 bank-quarter outcomes.")
metrics = actual_scores()
observations = test_observations()
if metrics is None or observations is None:
    st.error("This section requires the saved Notebook 03 evaluation CSVs in app_data/.")
    st.stop()
# The original frozen predictions remain the source of the detailed diagnostics.
try:
    comparison, quarterly = load_supplementary_results(ROOT, metrics, observations)
except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
    st.warning(f"Four-method summaries unavailable or inconsistent: {exc}. Showing original frozen results only.")
    comparison = metrics.copy()
    comparison["method"] = comparison["method"].replace({"Best ML (chosen on 2024): Random Forest": "Random Forest"})
    quarterly = observations.groupby("target_quarter", as_index=False).agg(
        Persistence=("absolute_error_persistence", "mean"),
        **{"Random Forest": ("absolute_error_best_ml", "mean")})
    complete = False
else:
    complete = True

section("2025 test performance", "17,888 bank-quarter observations. The original selection used 2024 validation MAE; no 2025 retuning or reselection.")
columns = ["method", "MAE", "RMSE", "R2"] + (["evaluation_status"] if complete else [])
metrics_display = comparison[columns].copy()
for label in ("MAE", "RMSE", "R2"):
    metrics_display[label] = metrics_display[label].map(lambda value: f"{value:.6f}")
st.table(metrics_display.rename(columns={"method": "Method", "R2": "R²", "evaluation_status": "Evaluation"}).set_index("Method"))
st.caption("MAE and RMSE are percentage-point errors; R² is dimensionless, not classification accuracy. Original frozen = Persistence and Random Forest. Supplementary = Ridge and boosting, refitted on data through 2024 using fixed validation settings after the original 2025 analysis.")

left, right = st.columns(2, gap="large")
with left:
    section("The metric trade-off")
    metric = st.selectbox("Compare", ["MAE", "RMSE", "R2"], format_func=lambda x: "R²" if x == "R2" else x)
    fig = performance_bar(comparison, metric, MODEL_COLORS)
    chart(fig, 350)
    explanations = {"MAE":"Lower is better: average absolute error in percentage points. Each bank-quarter has equal weight.", "RMSE":"Lower is better: penalises larger errors more strongly.", "R2":"Higher is better: relative squared-error performance against the mean reference, not accuracy."}
    st.caption(explanations[metric])
with right:
    section("Do forecasting errors increase across 2025?")
    long = quarterly.melt(id_vars="target_quarter", var_name="method", value_name="MAE")
    fig = px.line(long, x="target_quarter", y="MAE", color="method", markers=True,
                  color_discrete_map=MODEL_COLORS, labels={"target_quarter": "Target quarter", "MAE": "MAE (pp)", "method": "Method"})
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    chart(fig, 390)

if complete:
    st.info("Persistence has the lowest observed MAE; Ridge has the lowest observed RMSE and highest R². Random Forest remains the original validation-selected trained alternative used in the simulator. These test results do not change that selection.")
    section("Prediction validity", "The target is a percentage ratio. Predictions outside 0–100% are invalid for this application; the original evaluation retains raw predictions without clipping.")
    invalid = comparison[["method", "below_0", "above_100"]].copy()
    invalid[["below_0", "above_100"]] = invalid[["below_0", "above_100"]].astype(int)
    st.table(invalid.rename(columns={"method": "Method", "below_0": "Below 0%", "above_100": "Above 100%"}).set_index("Method"))
    bad = int(invalid.loc[invalid.method.eq("Histogram Gradient Boosting"), "below_0"].iloc[0])
    st.caption(f"Boosting returned {bad} negative predictions. This illustrates a limitation of unconstrained regression. The raw supplementary predictions are not used by the deployed simulator.")

st.divider()
section("Original frozen experiment: detailed diagnostics", "The remaining bank-level plots, outcome bands, event-detection results and permutation importance concern the original Persistence / Random Forest experiment only. Supplementary prediction-level data are not bundled with the app.")
section("Which bank-quarter outcomes are difficult?", "Risk bands use the ACTUAL future value, and are for after-the-fact diagnosis only—not inputs to live forecasts.")
obs = observations.copy()
obs["outcome_band"] = pd.cut(obs[TARGET], bins=[-np.inf, 1, 3, np.inf],
                             labels=["Below 1%", "1% to below 3%", "3% or above"], right=False)
group = obs.groupby("outcome_band", observed=True).agg(
    count=(TARGET, "size"),
    persistence_MAE=("absolute_error_persistence", "mean"),
    forest_MAE=("absolute_error_best_ml", "mean")).reset_index()
band_long = group.melt(id_vars=["outcome_band", "count"], var_name="method", value_name="MAE")
band_long["method"] = band_long["method"].map({"persistence_MAE":"Persistence", "forest_MAE":"Random Forest"})
fig = px.bar(band_long,
             x="outcome_band", y="MAE", color="method", barmode="group",
             color_discrete_map=MODEL_COLORS,
             labels={"outcome_band": "Actual next-quarter ratio", "MAE": "Mean absolute error (pp)"})
chart(fig)
group_display = group.copy()
for label in ("persistence_MAE", "forest_MAE"):
    group_display[label] = group_display[label].map(lambda value: f"{value:.4f}")
st.table(group_display.rename(columns={"outcome_band":"Actual next-quarter ratio", "count":"Observations", "persistence_MAE":"Persistence MAE (pp)", "forest_MAE":"Random Forest MAE (pp)"}).set_index("Actual next-quarter ratio"))

with st.expander("Inspect actual versus predicted ratios"):
    sample = observations.sample(n=min(3500, len(observations)), random_state=42)
    choice = st.radio("Method", ["Persistence", "Validation-selected Random Forest"], horizontal=True)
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
                    "This regressor was selected by validation MAE, not trained specifically for event detection."
                )

importance = csv_data("fdic_validation_permutation_importance.csv")
if importance is not None:
    section("What the trained Random Forest depended on", "2024 validation permutation importance; a model-dependence measure, NOT a causal effect.")
    display_importance = importance.copy()
    display_importance["predictor"] = display_importance["feature"].replace({"NCLNLSR":"Current noncurrent-loan ratio", "lag_1_nclnlsr":"Previous-quarter ratio", "deposit_asset_ratio":"Deposit-to-asset ratio", "log_assets":"Log-transformed assets"})
    fig = px.bar(display_importance.sort_values("MAE_increase_mean"), x="MAE_increase_mean", y="predictor",
                 orientation="h", color_discrete_sequence=["#007F7B"],
                 labels={"MAE_increase_mean": "MAE increase after shuffling (pp)", "predictor": "Predictor"})
    chart(fig, 300)

st.info("Original frozen comparison: Random Forest had slightly better RMSE and R² than persistence, but higher MAE. Persistence remains the validation-selected recommendation; no 2025 retuning or reselection was performed.")
