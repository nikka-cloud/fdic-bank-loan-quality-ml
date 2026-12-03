"""Research overview: a decision-support narrative, not a claim of regulatory status."""
import streamlit as st
import plotly.express as px

from app_shared import heading, metric_strip, chart, actual_scores, test_observations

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
if scores is not None and {"method", "MAE", "RMSE", "R2"}.issubset(scores.columns):
    left, right = st.columns([1.1, .9], gap="large")
    with left:
        st.subheader("The evidence from the 2025 test")
        fig = px.bar(scores, x="method", y="MAE", color="method",
                       color_discrete_sequence=["#007F7B", "#C08A43"],
                       labels={"MAE": "MAE (percentage points)", "method": "Method"},
                       title="Average error · lower is better")
        fig.update_layout(showlegend=False)
        chart(fig, 330)
    with right:
        st.subheader("What the experiment concluded")
        base = scores.loc[scores["method"].str.fullmatch("Persistence", case=False)]
        ml = scores.loc[~scores["method"].str.fullmatch("Persistence", case=False)]
        if not base.empty and not ml.empty:
            st.metric("Persistence MAE", f"{base.iloc[0]['MAE']:.5f} pp")
            st.metric("Best trained model MAE", f"{ml.iloc[0]['MAE']:.5f} pp")
        st.info("The persistence forecast was preferred on the preselected 2024 validation MAE criterion. The trained Random Forest was slightly better on 2025 RMSE and R², not MAE.")
else:
    st.warning("Final metrics are missing. Add the Notebook 03 CSV outputs to app_data/.")

st.divider()
st.subheader("How the research was conducted")
cols = st.columns(4, gap="medium")
for col, n, title, text in zip(cols, ["01", "02", "03", "04"],
    ["Collect", "Understand", "Forecast", "Challenge"],
    ["Retrieve and verify FDIC bank-quarter records.",
     "Examine distributions, gaps, ratios and historical predictors.",
     "Compare Ridge, Random Forest and Boosting with persistence.",
     "Test additional variables, changing periods and severe deterioration."]):
    with col:
        with st.container(border=True):
            st.caption(n)
            st.markdown(f"**{title}**")
            st.write(text)

st.caption("Metric unit: percentage points in the noncurrent-loan ratio. Public data source: FDIC BankFind financials. This is not a bank credit rating or a forecast of insolvency.")
