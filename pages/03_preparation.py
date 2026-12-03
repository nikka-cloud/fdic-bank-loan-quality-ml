"""Explain verified features without turning the UI into a technical notebook."""
import numpy as np
import pandas as pd
import streamlit as st

from app_shared import heading, metric_strip, section, parquet_data
from ml_core import CORE_FEATURES, preview_financial_features, usd_thousands_label, assess_scenario

heading("From statements to features", "03 / DATA PREPARATION",
        "See why each predictor exists, how leakage was prevented, and what the model actually receives.")
metric_strip([
    ("Training", "73,275", "Targets through 2023"),
    ("Validation", "18,390", "2024 target year"),
    ("Final test", "17,888", "2025 target year"),
])

section("Five decisions behind trustworthy inputs", "Our preparation process is the bridge between raw bank financial reports and fair model evaluation.")
steps = [
    ("01 · Check the source", "Verify one record per bank and quarter and confirm the next-quarter target belongs to that same bank.",
     "Why: duplicate or mismatched quarters could falsely improve forecasting scores."),
    ("02 · Respect time", "Train on historical outcomes, tune using 2024, and reserve 2025 for final evaluation.",
     "Why: a forecast should never learn from the future it is supposed to predict."),
    ("03 · Describe banks fairly", "Use current and previous loan quality, log(1 + assets), and deposits divided by assets.",
     "Why: relative funding and transformed bank size are easier to compare across institutions."),
    ("04 · Handle missing history", "Fill missing previous-quarter ratios using only the training-set median and record that the lag was missing.",
     "Why: a bank's first observed quarter often lacks earlier data; we do not need to discard it."),
    ("05 · Scale when needed", "Standardize variables inside Ridge's fitted pipeline; tree-based models use the original feature scale.",
     "Why: Ridge's regularization is scale-sensitive, but tree splits are not."),
]
for label, what, why in steps:
    with st.expander(label, expanded=False):
        st.write(what)
        st.caption(why)

st.divider()
section("Try the feature transformations", "Example inputs show the exact row-wise formulas used in Notebook 02; no model is retrained here.")
with st.form("feature_calculator"):
    c1, c2 = st.columns(2)
    current = c1.number_input("Current noncurrent-loan ratio (%)", 0.0, 100.0, .75, .05,
                              help="Enter 0.75 for 0.75%, not 75%.")
    assets = c1.number_input("Total assets (USD thousands)", min_value=1.0, value=350000.0, step=10000.0,
                             help="350,000 means $350 million. FDIC financial totals are reported in USD thousands.")
    deposits = c2.number_input("Total deposits (USD thousands)", min_value=0.0, value=280000.0, step=10000.0,
                               help="280,000 means $280 million. Use the same units as assets.")
    has_lag = c2.checkbox("Previous-quarter ratio available", value=True)
    previous = c2.number_input("Previous noncurrent-loan ratio (%)", 0.0, 100.0, .70, .05,
                               disabled=not has_lag)
    submit = st.form_submit_button("Calculate engineered predictors", type="primary")
st.caption(
    f"Financial amount equivalents: assets **{usd_thousands_label(assets)}**, "
    f"deposits **{usd_thousands_label(deposits)}**. The API inputs themselves stay in USD thousands."
)
if submit:
    severity, explanation = assess_scenario(assets, deposits)
    if severity == "block":
        st.error(explanation)
    else:
        if severity == "warn":
            st.warning(explanation)
        row = preview_financial_features(current, assets, deposits, previous if has_lag else None)
        display = pd.DataFrame([
            ("Current noncurrent ratio", f"{row.loc[0, 'NCLNLSR']:.3f}%"),
            ("Log of assets", f"{row.loc[0, 'log_assets']:.4f}"),
            ("Deposits / assets", f"{row.loc[0, 'deposit_asset_ratio']:.3f} ({row.loc[0, 'deposit_asset_ratio']:.1%})"),
            ("Previous-quarter ratio", "Missing — handled by fitted pipeline" if not has_lag else f"{row.loc[0, 'lag_1_nclnlsr']:.3f}%"),
        ], columns=["Predictor", "Calculated value"])
        st.table(display.set_index("Predictor"))
        st.caption("The imputation median and scaling parameters belong to the previously fitted model pipeline; they are not learned by this calculator.")

st.divider()
train = parquet_data("fdic_train_features.parquet")
if train is not None:
    missing_lags = int(train["lag_1_nclnlsr"].isna().sum())
    st.write(f"**Training-data finding:** {missing_lags:,} of {len(train):,} records "
             f"({missing_lags / len(train):.2%}) lack a previous-quarter loan-quality ratio. "
             "Other four-feature inputs are checked for missingness below.")
    with st.expander("Technical details: actual training-feature audit (read-only)"):
        feature_summary = pd.DataFrame({
            "Feature": CORE_FEATURES,
            "Missing records": [f"{int(train[x].isna().sum()):,}" for x in CORE_FEATURES],
            "Missing share": [f"{train[x].isna().mean():.2%}" for x in CORE_FEATURES],
            "Training median": [f"{train[x].median():.4f}" for x in CORE_FEATURES],
        })
        st.table(feature_summary.set_index("Feature"))
        st.caption("This is an audit of the real training partition, not an editable spreadsheet. Missing lags are imputed only inside a fitted pipeline.")
else:
    st.info("Add the processed training Parquet file to app_data/ to inspect training missingness.")

st.caption("Data-quality rule: unusual banking observations were investigated, not automatically deleted. No future target value enters predictor construction.")
