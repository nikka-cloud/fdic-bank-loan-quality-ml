"""Research overview: a decision-support narrative, not a claim of regulatory status."""
import streamlit as st
import plotly.express as px

from app_shared import ROOT, heading, metric_strip, chart, actual_scores, test_observations
from supplementary_results import MODEL_COLORS, load_supplementary_results
from ui_refinements import performance_bar

heading("The loan-quality outlook", "LQ / BANKING RESEARCH OBSERVATORY",
        "Forecasting the next quarter's share of noncurrent bank loans from real FDIC financial reports.")
st.markdown("""<div class="hero"><div class="hero-overline">INDEPENDENT FDIC DATA STUDY · 2020–2025</div>
<h2>When the simplest forecast wins,<br/>the evidence matters.</h2>
<p>We compared three trained regression approaches with a transparent historical benchmark. Explore the data, inspect our preparation decisions, reproduce a model experiment, and test your own illustrative bank scenario.</p>
</div>""", unsafe_allow_html=True)

metric_strip([
    ("Quarterly bank records", "114,795", "24 quarters, before next-quarter target construction"),
    ("Forecast pairs", "109,553", "Observations with a known adjacent-quarter outcome"),
    ("Unique banks", "5,242", "In the original FDIC historical panel"),
    ("Reported period", "2020–2025", "The dataset contains 24 quarterly reports"),
])
st.caption(
    "**Who is this for?** Banking analytics students, researchers and analysts who want "
    "to explore public bank loan-quality data, test forecasting methods and understand their limitations. "
    "It is not a banking-service portal, bank credit rating, or a real-time regulatory alert."
)
st.write("")
scores = actual_scores()
observations = test_observations()
if scores is not None and observations is not None:
    try:
        comparison, _ = load_supplementary_results(ROOT, scores, observations)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        st.warning(f"Four-method summaries unavailable or inconsistent: {exc}. Showing original frozen results only.")
        comparison = scores.copy()
        comparison["method"] = comparison["method"].replace({"Best ML (chosen on 2024): Random Forest": "Random Forest"})
        complete = False
    else:
        complete = True
    left, right = st.columns([1.1, .9], gap="large")
    with left:
        st.subheader("The evidence from the 2025 test")
        fig = performance_bar(comparison, "MAE", MODEL_COLORS)
        chart(fig, 330)
        if complete:
            st.caption("Original frozen evaluation: Persistence and Random Forest. Supplementary: Ridge and boosting, fixed 2024 settings on the same 17,888 outcomes.")
    with right:
        st.subheader("What the experiment concluded")
        base = comparison.loc[comparison.method.eq("Persistence")].iloc[0]
        forest = comparison.loc[comparison.method.eq("Random Forest")].iloc[0]
        st.metric("Persistence MAE", f"{base['MAE']:.5f} pp")
        st.metric("Validation-selected ML (Forest) MAE", f"{forest['MAE']:.5f} pp")
        if complete:
            ridge = comparison.loc[comparison.method.eq("Ridge")].iloc[0]
            st.metric("Ridge test RMSE", f"{ridge['RMSE']:.5f} pp", help="Lowest observed RMSE in the four-method comparison; not a new model-selection decision.")
            st.info("Persistence remains the 2024 MAE-selected recommendation. Ridge has the best observed 2025 RMSE and R² among these methods, but the original Random Forest selection is unchanged.")
        else:
            st.info("Persistence was preferred on 2024 validation MAE. Random Forest was slightly better on the original 2025 RMSE and R², not MAE.")
else:
    st.warning("Original frozen test metrics or predictions are missing from app_data/.")

st.divider()
st.subheader("From financial records to forecasting evidence")
st.caption("Five notebooks, one research question. Follow the workflow from the public source to the final comparison.")
st.markdown("""<div class="lq-workflow">
<div class="lq-stage"><span class="lq-step">01 / DATA</span><h3>Collect</h3><strong>114,795 records</strong><p>Retrieve FDIC reports and verify bank-quarter keys and next-quarter targets.</p></div>
<div class="lq-stage"><span class="lq-step">02 / EDA</span><h3>Prepare</h3><strong>109,553 forecast pairs</strong><p>Inspect skew, correlations and missing history; build leakage-safe predictors.</p></div>
<div class="lq-stage"><span class="lq-step">03 / MODELS</span><h3>Compare</h3><strong>22 ML candidates</strong><p>Test three regression families against persistence using 2024 validation MAE.</p></div>
<div class="lq-stage"><span class="lq-step">04 / ROBUSTNESS</span><h3>Challenge</h3><strong>4 historical folds</strong><p>Explore extra financial indicators and the limits of deterioration detection.</p></div>
<div class="lq-stage"><span class="lq-step">05 / EVALUATION</span><h3>Complete</h3><strong>17,888 test rows</strong><p>Compare all four methods; preserve the original selection and fixed settings.</p></div>
</div>""", unsafe_allow_html=True)
st.caption("2020–2023: candidate fitting  ·  2024: selection  ·  2025: original test and subsequent fixed-configuration comparison. No 2025 retuning.")
a, b, c = st.columns(3)
a.page_link("pages/02_explorer.py", label="Explore the data", icon=":material/monitoring:")
b.page_link("pages/04_model_studio.py", label="Try model training", icon=":material/model_training:")
c.page_link("pages/05_evaluation.py", label="Compare the evidence", icon=":material/analytics:")

st.caption("Metric unit: percentage points in the noncurrent-loan ratio. Public data source: FDIC BankFind financials. This is not a bank credit rating or a forecast of insolvency.")
