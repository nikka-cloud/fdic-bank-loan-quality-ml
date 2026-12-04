"""Read completed hyperparameter experiment, then optionally train on historical periods.

The interactive training lab uses 2024 only for evaluation and never evaluates 2025.
"""
import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_shared import heading, section, chart, csv_data, parquet_data
from ml_core import CORE_FEATURES, TARGET, make_pipeline, scores

heading("Model studio", "04 / MODEL TRAINING",
        "Three distinct learning methods, one persistence benchmark, and transparent validation-based tuning.")
st.info("**Research protocol:** historical targets through 2023 are for training; 2024 is for model selection; 2025 contains the original frozen and subsequent fixed-configuration evaluations. Interactive training below uses only historical fitting data and 2024 validation.")

with st.expander("Why these three algorithms and a benchmark?"):
    st.write("**Persistence:** a no-training reference supported by strong consecutive-quarter correlation; it cannot predict changes.")
    st.write("**Ridge:** regularised linear regression stabilises coefficients but assumes additive linear relationships in the transformed features.")
    st.write("**Random Forest:** averaged trees capture nonlinear interactions but may smooth rare extreme outcomes and extrapolate poorly.")
    st.write("**Histogram Gradient Boosting:** sequential trees learn residual patterns; learning rate and tree complexity control flexibility, but raw predictions can be outside the ratio domain.")
    st.caption("Selection uses validation MAE; training objectives are squared-error based by default, not MAE. RMSE and R² provide complementary evidence.")

search = csv_data("fdic_validation_search.csv")
if search is not None:
    section("Completed Notebook 03 search", "23 rows: one persistence reference and 22 ML candidate evaluations. Lower 2024 validation MAE is better.")
    top = search.sort_values("MAE").groupby(["algorithm", "feature_group"], as_index=False).first()
    top = top.assign(display_algorithm=top["algorithm"].replace({"Histogram Gradient Boosting":"Histogram Boosting"}), display_group=top["feature_group"].replace({"core":"Four core features", "ratio_only":"Current ratio only"}))
    fig = px.bar(top, x="MAE", y="display_algorithm", color="display_group", orientation="h", barmode="group",
                 color_discrete_sequence=["#007F7B", "#C08A43", "#66778B"],
                 labels={"MAE": "Validation MAE (pp)", "display_group": "Feature set", "display_algorithm":"Method"})
    fig.update_yaxes(title=None, automargin=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    chart(fig)
    selected = st.selectbox("Filter all experiment records", ["All algorithms"] + sorted(search["algorithm"].unique().tolist()))
    show = search if selected == "All algorithms" else search.loc[search["algorithm"].eq(selected)]
    st.dataframe(show.sort_values("MAE").round(5), width="stretch", hide_index=True)
else:
    st.warning("The Notebook 03 validation-search CSV is missing from app_data/.")

st.divider()
section("Train a model interactively", "This is a genuine on-demand training demonstration using FDIC training records; it does not replace the frozen research experiment.")
train = parquet_data("fdic_train_features.parquet")
valid = parquet_data("fdic_validation_features.parquet")
if train is None or valid is None:
    st.warning("Training requires the two prepared Parquet files from Notebook 02 in `app_data/`.")
    st.stop()

st.caption("Original experiment configuration: Ridge / Random Forest / Histogram Gradient Boosting, compared using target-quarter 2024 MAE. The training size option below lets you explore computation trade-offs; smaller samples are demonstrations, not published results.")
# Place algorithm outside the form so choosing it immediately updates the visible controls.
# Widgets *inside* a Streamlit form do not trigger a rerun until submission.
algorithm = st.selectbox("Choose algorithm", ["Ridge", "Random Forest", "Histogram Gradient Boosting"])
with st.form("training_workbench"):
    group = st.radio("Predictors", ["Core — four engineered features", "Persistence signal only"], horizontal=True)
    sample_size = st.selectbox("Training observations", ["5,000 (quick demonstration)", "20,000", "All 73,275"])
    # Show settings only for the algorithm being trained; other sliders implied
    # they influenced the result when in reality those settings were ignored.
    alpha, trees, depth, forest_leaf, rate, iterations = 0.1, 100, 10, 10, 0.05, 120
    if algorithm == "Ridge":
        alpha = st.select_slider("Regularization strength (alpha)", [0.1, 1.0, 10.0, 100.0], value=0.1,
                                 help="Larger values discourage large model coefficients more strongly.")
    elif algorithm == "Random Forest":
        a, b, c = st.columns(3)
        trees = a.select_slider("Number of trees", [40, 60, 100], value=100)
        depth = b.select_slider("Maximum tree depth", [6, 10, 16], value=10)
        forest_leaf = c.select_slider("Minimum observations per leaf", [5, 10, 20], value=10)
    else:
        a, b = st.columns(2)
        rate = a.select_slider("Boosting learning rate", [0.05, 0.10], value=0.05)
        iterations = b.select_slider("Boosting iterations", [80, 120, 150], value=120)
    run = st.form_submit_button("Fit on historical training; evaluate on 2024", type="primary")

if run:
    features = CORE_FEATURES if group.startswith("Core") else ["NCLNLSR"]
    n = len(train) if sample_size.startswith("All") else int(sample_size.split()[0].replace(",", ""))
    sample = train.sample(n=min(n, len(train)), random_state=42)
    params = (
        {"alpha": alpha} if algorithm == "Ridge"
        else {"n_estimators": trees, "max_depth": depth, "min_samples_leaf": forest_leaf}
        if algorithm == "Random Forest"
        else {"learning_rate": rate, "max_iter": iterations, "max_leaf_nodes": 15}
    )
    model = make_pipeline(algorithm, params)
    with st.spinner("Fitting using training records only…"):
        model.fit(sample[features], sample[TARGET])
        pred = model.predict(valid[features])
    trial = scores(valid[TARGET], pred)
    baseline = scores(valid[TARGET], valid["NCLNLSR"])
    st.success("Model fitted; no 2025 test observations were accessed.")
    m1, m2, m3 = st.columns(3)
    m1.metric("2024 model MAE", f"{trial['MAE']:.5f} pp")
    m2.metric("2024 persistence MAE", f"{baseline['MAE']:.5f} pp")
    m3.metric("Difference · model minus persistence", f"{trial['MAE'] - baseline['MAE']:+.5f} pp")
    st.caption(f"Actual validation records: {len(valid):,}; training sample: {len(sample):,}; hyperparameters: {json.dumps(params)}")
    st.write("**Plain-language interpretation:** a positive MAE difference means the trained model made larger absolute errors on average than repeating each bank's latest ratio.")
