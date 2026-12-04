"""Historical exploration with clearly labelled dataset coverage and sampling."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_shared import heading, section, chart, parquet_data, test_observations, note_missing
from ml_core import TARGET
from ui_refinements import RANGE_MODES, display_limits, visible_plot_rows

heading("Explore the bank-quarter panel", "02 / DATA EXPLORER",
        "Inspect loan-quality distributions, relationships and year-by-year changes before modelling.")
source = parquet_data("fdic_forecasting_initial.parquet")
if source is not None:
    df = source.copy()
    dataset_label = "Full supervised FDIC panel (2020–2025)"
    df["REPDTE"] = pd.to_datetime(df["REPDTE"])
    df["year"] = df["REPDTE"].dt.year
else:
    df = test_observations()
    dataset_label = "2025 held-out evaluation sample only"
    if df is not None:
        df["year"] = pd.to_datetime(df["REPDTE"]).dt.year
if df is None:
    note_missing("fdic_forecasting_initial.parquet")
    st.stop()

st.caption(
    f"Data displayed: **{dataset_label}**. The year filter applies to the bank's "
    "**reporting quarter**; its known next-quarter outcome may fall in the following year. "
    "This is descriptive analysis, not evidence of causation."
)
needed = {"CERT", "NCLNLSR", TARGET, "year"}
if not needed.issubset(df.columns):
    st.error(f"Dataset schema is incomplete: {sorted(needed - set(df.columns))}")
    st.stop()

def reset_explorer_filters():
    """Restore the complete historical panel after an exploratory drill-down."""
    st.session_state["lq_explorer_years"] = []
    st.session_state["lq_explorer_ratio"] = 0.0
    st.session_state["lq_explorer_cert"] = ""
    st.session_state["lq_explorer_range"] = RANGE_MODES[0]


with st.container(border=True):
    a, b, c = st.columns([1.2, 1.3, 1.4])
    years = sorted(int(y) for y in df["year"].dropna().unique())
    # Empty selection intentionally means all available reporting years.
    # This gives an informative full-panel overview without crowded year chips.
    focus_years = a.multiselect(
        "Focus years (optional)", years, default=[],
        placeholder=f"All reporting years ({years[0]}–{years[-1]})",
        help="Leave empty to include every reporting year. Pick specific years to compare selected periods.",
        key="lq_explorer_years",
    )
    selected_years = focus_years or years
    min_ratio = b.slider("Minimum current ratio (%)", min_value=0.0, max_value=10.0,
                         value=0.0, step=0.25, key="lq_explorer_ratio")
    bank_id = c.text_input("Filter by FDIC certificate (optional)", placeholder="e.g., 14",
                           key="lq_explorer_cert")
    st.button("Reset exploration filters", on_click=reset_explorer_filters,
              help="Show every year, all current-ratio values, and all banks.")

st.caption(
    "Showing all reporting years" if not focus_years else
    "Focused reporting years: " + ", ".join(map(str, selected_years))
)
view = df.loc[df["year"].isin(selected_years) & df["NCLNLSR"].ge(min_ratio)].copy()
if bank_id.strip():
    if not bank_id.strip().isdigit():
        st.warning("FDIC certificates are numeric. Remove non-numeric characters.")
    else:
        view = view.loc[view["CERT"].astype(str).eq(bank_id.strip())]
if view.empty:
    st.warning("No observations match those filters. Adjust your selection.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Visible observations", f"{len(view):,}")
m2.metric("Banks", f"{view['CERT'].nunique():,}")
m3.metric("Current ratio · median", f"{view['NCLNLSR'].median():.3f}%")
m4.metric("Next-quarter ratio · median", f"{view[TARGET].median():.3f}%")

section("Explore distributions and relationships", "Choose the display range without changing the filtered dataset or its statistics.")
mode = st.radio("Chart range", RANGE_MODES, horizontal=True, key="lq_explorer_range",
                help="Adaptive covers filtered observations; focused zooms into ordinary ratios; full uses the available source range.")
hist_max, scatter_max = display_limits(view, df, TARGET, mode)
hist_rows, scatter_rows = visible_plot_rows(view, TARGET, hist_max, scatter_max)
left, right = st.columns(2, gap="large")
with left:
    section("Loan-quality distribution", f"{len(hist_rows):,} of {len(view):,} filtered outcomes within 0–{hist_max:g}%. Counts outside this display are not removed from the data.")
    if hist_rows.empty:
        st.info("No outcomes in this display range. Select Adaptive or Full to see them.")
    else:
        fig = px.histogram(hist_rows, x=TARGET, nbins=55,
                           labels={TARGET: "Actual next-quarter ratio (%)"},
                           color_discrete_sequence=["#007F7B"])
        fig.update_xaxes(range=[0, hist_max]); fig.update_yaxes(title="Observations")
        chart(fig)
with right:
    sample = scatter_rows.sample(min(3000, len(scatter_rows)), random_state=42)
    section("Current vs following quarter", f"{len(scatter_rows):,} of {len(view):,} filtered pairs in the 0–{scatter_max:g}% window; {len(sample):,} plotted. Dashed line = no change.")
    if sample.empty:
        st.info("No pairs in this focused window. Select Adaptive or Full to reveal higher ratios.")
    else:
        fig = px.scatter(sample, x="NCLNLSR", y=TARGET, opacity=.32,
                         labels={"NCLNLSR": "Current ratio (%)", TARGET: "Following quarter ratio (%)"},
                         color_discrete_sequence=["#C08A43"])
        fig.update_xaxes(range=[0, scatter_max]); fig.update_yaxes(range=[0, scatter_max])
        fig.add_shape(type="line", x0=0, y0=0, x1=scatter_max, y1=scatter_max,
                      line=dict(color="#10253A", width=1, dash="dash"))
        chart(fig)

# Descriptive association for the user's filtered view, not model selection evidence.
with st.expander("Correlation of filtered financial variables"):
    variables = [x for x in ("ASSET", "DEP", "NCLNLSR", TARGET) if x in view]
    labels = {"ASSET":"Assets", "DEP":"Deposits", "NCLNLSR":"Current ratio", TARGET:"Next-quarter ratio"}
    st.caption(f"Pearson correlation on {len(view):,} filtered records. Constant or insufficient values have undefined correlation. This is descriptive, not the training-only research correlation or evidence of causation.")
    corr = view[variables].corr().rename(index=labels, columns=labels)
    if corr.notna().any().any():
        fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".3f", aspect="auto", labels={"color":"Pearson r"})
        chart(fig, 350)
    else:
        st.info("Not enough variation to calculate correlation for this selection.")

if "REPDTE" in view.columns:
    section(
        "Quarterly trend",
        "Outcomes are grouped by the quarter when the input financial report was recorded. "
        "Gaps mean filtered-out reporting quarters, not a continuous trend. "
        "Banks present in the sample can also change over time.",
    )
    origin_quarter = view["REPDTE"].dt.to_period("Q")
    trends = view.groupby(origin_quarter).agg(
        median_ratio=(TARGET, "median"),
        mean_ratio=(TARGET, "mean"),
        observations=(TARGET, "size"),
    )
    # Reintroduce excluded quarters as missing; Plotly must not join across them.
    full_quarters = pd.period_range(trends.index.min(), trends.index.max(), freq="Q")
    trends = trends.reindex(full_quarters)
    trends.index.name = "report_quarter"
    trends = trends.reset_index()
    trends["report_quarter"] = trends["report_quarter"].astype(str)
    trend_long = trends.melt(
        id_vars="report_quarter", value_vars=["median_ratio", "mean_ratio"],
        var_name="summary", value_name="ratio"
    )
    trend_long["summary"] = trend_long["summary"].map({"median_ratio":"Median", "mean_ratio":"Mean"})
    fig = px.line(
        trend_long, x="report_quarter", y="ratio", color="summary",
        category_orders={"report_quarter": full_quarters.astype(str).tolist()},
        color_discrete_map={"Median": "#007F7B", "Mean": "#C08A43"},
        labels={"report_quarter": "Origin reporting quarter", "ratio": "Following-quarter noncurrent ratio (%)"},
    )
    fig.update_traces(connectgaps=False)
    chart(fig)

with st.expander("View descriptive statistics and the filtered records (read-only)"):
    st.caption("Tables are view-only; select a cell to copy it. Filters above control what is displayed.")
    columns = [x for x in ("ASSET", "DEP", "NCLNLSR", TARGET) if x in view]
    summary = view[columns].describe(percentiles=[.25, .5, .75, .95, .99]).T
    summary["variance"] = view[columns].var()
    st.dataframe(summary, width="stretch")
    st.caption("Record preview: first 200 filtered rows; CSV download includes every filtered row.")
    st.dataframe(view.head(200), width="stretch", hide_index=True)
    st.download_button("Download filtered observations (CSV)",
                       view.to_csv(index=False).encode("utf-8"),
                       file_name="fdic_exploration_filtered.csv", mime="text/csv")
