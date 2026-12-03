"""Reproducible point inference, carefully differentiated from a real-time FDIC filing."""
import numpy as np
import pandas as pd
import streamlit as st

from app_shared import heading, model_metadata, load_frozen_model
from ml_core import CORE_FEATURES, preview_financial_features, usd_thousands_label, assess_scenario

heading("Forecast simulator", "06 / ONE-QUARTER OUTLOOK",
        "Enter illustrative current-quarter bank statistics and compare the persistence benchmark with the frozen trained model.")
st.info("This is an **illustrative scenario calculator**, not a live connection to an institution's latest FDIC filing. Enter values that would actually be known at forecast time.")

with st.form("forecast_form"):
    a, b = st.columns(2, gap="large")
    current = a.number_input("Current noncurrent-loan ratio (%)", min_value=0.0, max_value=100.0,
                             value=0.75, step=0.05, help="0.75 means 0.75%, not 75%")
    previous_available = a.checkbox("Previous-quarter loan-quality ratio known", value=True)
    previous = a.number_input("Previous-quarter noncurrent ratio (%)", min_value=0.0,
                              max_value=100.0, value=0.70, step=0.05,
                              disabled=not previous_available)
    assets = b.number_input(
        "Total assets (USD thousands)", min_value=1.0,
        value=350000.0, step=10000.0,
        help="350,000 means $350 million of assets; monetary FDIC fields use USD thousands.",
    )
    deposits = b.number_input(
        "Total deposits (USD thousands)", min_value=0.0,
        value=280000.0, step=10000.0,
        help="280,000 means $280 million of deposits. Use the same units as assets.",
    )
    st.caption("These are current-quarter financial totals, not future targets. Enter the FDIC values in USD thousands.")
    forecast = st.form_submit_button("Generate one-quarter forecast", type="primary")

st.caption(
    f"Entered financial amounts: assets **{usd_thousands_label(assets)}**; "
    f"deposits **{usd_thousands_label(deposits)}**. "
    "The underlying model still receives the original USD-thousands figures."
)

if forecast:
    severity, explanation = assess_scenario(assets, deposits)
    if severity == "block":
        st.error(explanation)
        st.stop()
    if severity == "warn":
        st.warning(explanation)
    features = preview_financial_features(current, assets, deposits,
                                          previous if previous_available else None)
    st.subheader("Your forecast")
    left, right = st.columns(2, gap="large")
    left.metric("Persistence prediction", f"{current:.3f}%")
    left.caption("The recommended method under 2024 validation MAE: use the current quarter's ratio unchanged.")
    info = model_metadata()
    try:
        model = load_frozen_model()
    except Exception as exc:
        model = None
        st.warning("The model file could not be loaded. Check the exact scikit-learn version and saved artifact format. " + str(exc))

    if model is None:
        right.warning("Trained ML artifact missing. Copy `fdic_best_ml_pipeline.joblib` and `fdic_model_metadata.json` from your local `models/` into `app_data/` and redeploy.")
    elif not info or not info.get("feature_columns"):
        right.warning("Model metadata is missing. We cannot safely determine the model's expected predictors.")
    else:
        expected = list(info["feature_columns"])
        missing = sorted(set(expected) - set(features.columns))
        if missing:
            right.error(f"Cannot safely infer missing input features: {missing}")
        else:
            try:
                prediction = float(model.predict(features[expected])[0])
            except Exception as exc:
                right.error("ML prediction failed: " + str(exc))
            else:
                # A numerical model can extrapolate beyond the 0–100% target domain.
                # Never render an invalid prediction as a successful forecast.
                if not np.isfinite(prediction) or prediction < 0 or prediction > 100:
                    right.error(
                        "The trained regressor returned an invalid percentage. "
                        "No ML forecast is displayed for this scenario; review the inputs."
                    )
                else:
                    right.metric(
                        f"Trained {info.get('best_ml_algorithm', 'ML')} prediction",
                        f"{prediction:.3f}%",
                    )
                    right.caption(
                        "This is the selected trained ML alternative, "
                        "not the MAE-winning recommendation."
                    )

    if not previous_available:
        st.caption("Missing historical ratio is represented by NaN; the saved pipeline applies its fitted imputation rule.")
    with st.expander("Inspect the four engineered predictors (read-only)"):
        st.table(features.T.rename(columns={0: "Model input"}))
    st.warning("These forecasts do not provide calibrated uncertainty intervals and were not validated as reliable alerts for sudden loan-quality deterioration.")
else:
    with st.expander("What will happen when you click Forecast?"):
        st.write("**1.** The form converts assets into log assets and deposits into a relative ratio. **2.** Persistence returns today's reported noncurrent-loan ratio. **3.** If the trusted Notebook 03 model and metadata are available, the fitted pipeline predicts from the same four features. **4.** No future outcome is used.")
