"""Transparent research framing, provenance, academic limitations and methods."""
import pandas as pd
import streamlit as st
from app_shared import heading, parquet_data, csv_data, model_metadata

heading("Research methods & limitations", "07 / SCIENTIFIC TRANSPARENCY",
        "What we tested, what our conclusions do—and do not—establish, and how to reproduce them.")

st.subheader("Research question")
st.write("Can current and historical bank loan quality, together with bank financial characteristics, predict next-quarter noncurrent-loan ratios more accurately than a persistence forecast?")
st.subheader("Study design")
st.dataframe(pd.DataFrame([
    ("Source", "FDIC BankFind Suite quarterly financials"),
    ("Forecast target", "Next-quarter bank noncurrent-loan ratio, percentage points"),
    ("Supervised observations", "109,553 bank-quarter forecast pairs"),
    ("Training", "Target years 2020–2023"),
    ("Validation", "Target year 2024; MAE primary"),
    ("Final held-out test", "Target year 2025"),
    ("Algorithms", "Ridge, Random Forest, Histogram Gradient Boosting"),
    ("Benchmark", "Persistence: next quarter equals current quarter"),
    ("Extended study", "Historical feature augmentation and retrospective yearly robustness checks"),
], columns=["Item", "Design"]), hide_index=True, width="stretch")

st.subheader("What the extensions revealed")
st.write("In the retrospective 2021–2024 analysis, expanded financial predictors did not materially improve pooled Random Forest MAE (approximately 0.21908 for core vs 0.21917 for expanded). Abrupt deteriorations were uncommon and poorly detected by these point regressors when using a strict 1-percentage-point change threshold.")

st.subheader("Limitations that affect interpretation")
for title, detail in [
    ("Reporting timing", "Quarter-end financial statements are not necessarily public at quarter-end. Real deployment must wait until all required origin-quarter data are available."),
    ("Repeated banks", "The same institutions appear over time; the test measures later quarters for a partly familiar bank population, not exclusively unseen banks."),
    ("Historical selection", "Supervised forecasting excludes final bank reports without a known next-quarter outcome; this may affect the observed institution population."),
    ("Severe deterioration", "Rare large jumps can dominate tail errors. This point-forecast system is not a reliable early-warning detector without further event-focused validation."),
    ("Exploratory extension", "Notebook 04's retrospective folds reuse fixed model settings; they should not be described as independent nested hyperparameter searches."),
    ("No causal claims", "Correlations and permutation importance indicate association and model reliance, not the causal effects of bank policy decisions."),
    ("2025 test already examined", "Any new tuning based on 2025 would make that period a development set rather than a fresh final test."),
]:
    with st.expander(title):
        st.write(detail)

st.subheader("Reproduce this work")
st.code("python -m streamlit run app.py", language="bash")
st.write("Run notebooks in order: 01 (acquisition), 02 (EDA/preparation), 03 (model selection and final testing), 04 (retrospective extensions). Run `python scripts/verify_project.py` from the repository root to validate processed split structure.")
st.write("**Primary public source:** [FDIC BankFind API documentation](https://api.fdic.gov/banks/docs). **Model library:** [scikit-learn documentation](https://scikit-learn.org/stable/). **App:** [Streamlit documentation](https://docs.streamlit.io/).")
st.caption("Independent student project; not official FDIC reporting. No live customer data, personal lending data or bank account details are used.")
