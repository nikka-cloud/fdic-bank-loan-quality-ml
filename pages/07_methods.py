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
    ("Final held-out test", "2025: original Persistence / Random Forest; supplementary Ridge / boosting"),
    ("Algorithms", "Ridge, Random Forest, Histogram Gradient Boosting"),
    ("Benchmark", "Persistence: next quarter equals current quarter"),
    ("Extended study", "Historical feature augmentation and retrospective yearly robustness checks"),
], columns=["Item", "Design"]), hide_index=True, width="stretch")

st.subheader("What the extensions revealed")
st.write("In the retrospective 2021–2024 analysis, expanded financial predictors did not materially improve pooled Random Forest MAE (approximately 0.21908 for core vs 0.21917 for expanded). Abrupt deteriorations were uncommon and poorly detected by these point regressors when using a strict 1-percentage-point change threshold.")

st.subheader("Supplementary four-method evaluation")
st.write("Notebook 05 and scripts/supplementary_2025.py reuse the frozen Persistence and Random Forest predictions. Ridge (alpha 0.1) and Histogram Gradient Boosting (learning rate 0.10, 150 iterations, 15 maximum leaf nodes, 40 minimum samples per leaf, early stopping disabled) use the best saved 2024 validation configurations and are refitted on 91,665 development rows through 2024. All four methods are compared on the same 17,888 test rows.")
st.write("The supplementary evaluation was completed after the original 2025 analysis. No test-based tuning or model reselection was performed. The application continues to use the original validation-selected Random Forest for illustrative ML inference; persistence remains the recommendation. The supplementary summaries are stored separately in results/supplementary_2025/.")

st.subheader("Limitations that affect interpretation")
st.caption("Each limitation follows from the data, experimental design or observed model behaviour.")
for title, detail in [
    ("01 · Financial reporting delays", "The dataset records quarter-end dates, not verified publication dates. The study therefore evaluates retrospective forecasts, not performance under real-time information availability."),
    ("02 · Repeated banking institutions", "The split separates target years, not banks. Results measure performance in later periods but do not establish generalisation to entirely unseen institutions."),
    ("03 · Dataset coverage and selection bias", "Target construction excluded 5,242 final bank observations because their following-quarter outcomes were unavailable. This may underrepresent institutions that stopped reporting; the effect has not been quantified."),
    ("04 · Sudden loan-quality deterioration", "At a 1 percentage-point threshold, neither persistence nor Random Forest correctly flagged any of the 619 actual 2025 events. Neither is a validated early-warning system under this definition."),
    ("05 · Retrospective feature experiments", "Notebook 04 reused previously selected settings across 2021–2024. These historical robustness checks were not independent nested hyperparameter searches."),
    ("06 · Association rather than causation", "Current and next-quarter ratios had a training Pearson correlation of 0.890. Correlation and permutation importance do not establish the causal effects of changing financial characteristics."),
    ("07 · Independence of test evaluation", "Ridge and Histogram Gradient Boosting were evaluated after the original 2025 analysis, using fixed 2024 settings. No test-driven retuning or reselection took place; a new independent period is needed to confirm future improvements."),
    ("08 · Prediction validity", "Boosting produced nine negative predictions among 17,888 test observations (about 0.05%). Unconstrained regression can yield invalid ratios; raw predictions were retained without clipping."),
    ("09 · Evaluation metric limitations", "MAE weights bank-quarters equally and treats overprediction and underprediction equally. It does not reflect different financial exposures or the potentially greater cost of underestimating deterioration."),
]:
    with st.expander(title):
        st.write(detail)

st.subheader("Reproduce this work")
st.code("python -m streamlit run app.py", language="bash")
st.write("Run notebooks in order: 01 (acquisition), 02 (EDA/preparation), 03 (model selection and final testing), 04 (retrospective extensions), 05 (supplementary fixed-configuration test comparison). Alternatively run `python scripts/supplementary_2025.py` from the repository root for the supplementary experiment. Run `python scripts/verify_project.py` from the repository root to validate processed split structure.")
st.write("**Primary public source:** [FDIC BankFind API documentation](https://api.fdic.gov/banks/docs). **Model library:** [scikit-learn documentation](https://scikit-learn.org/stable/). **App:** [Streamlit documentation](https://docs.streamlit.io/).")
st.caption("Independent student project; not official FDIC reporting. No live customer data, personal lending data or bank account details are used.")
