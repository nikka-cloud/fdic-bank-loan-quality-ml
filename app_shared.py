"""FDIC dashboard data access, theme and cached model loading.

Every displayed numerical result comes from saved notebook outputs or supplied public FDIC data.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "app_data"
COLORS = {"navy": "#10253A", "teal": "#007F7B", "gold": "#C08A43", "slate": "#66778B"}
PLOT_LAYOUT = {
    "font": {"family": "Arial, sans-serif", "color": COLORS["navy"]},
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "margin": {"l": 14, "r": 12, "t": 44, "b": 12},
}


def resolve_data(name: str) -> Path | None:
    """Use bundled public assets on Cloud; accept original local notebook outputs too."""
    paths = [
        ASSETS / name,
        ROOT / "data" / "processed" / name,
        ROOT / "results" / name,
    ]
    return next((path for path in paths if path.is_file()), None)


@st.cache_data(show_spinner=False)
def csv_data(name: str) -> pd.DataFrame | None:
    path = resolve_data(name)
    return pd.read_csv(path) if path else None


@st.cache_data(show_spinner=False)
def parquet_data(name: str) -> pd.DataFrame | None:
    path = resolve_data(name)
    return pd.read_parquet(path) if path else None


@st.cache_data(show_spinner=False)
def model_metadata() -> dict | None:
    for p in (ROOT / "app_data" / "fdic_model_metadata.json",
              ROOT / "models" / "fdic_model_metadata.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_resource(show_spinner=False)
def load_frozen_model():
    """Only load our own locally generated artifact, never a user-uploaded pickle."""
    for p in (ROOT / "app_data" / "fdic_best_ml_pipeline.joblib",
              ROOT / "models" / "fdic_best_ml_pipeline.joblib"):
        if p.is_file():
            return joblib.load(p)
    return None


def heading(title: str, eyebrow: str, description: str = ""):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    if description:
        st.markdown(f'<p class="lead">{description}</p>', unsafe_allow_html=True)


def section(label: str, explanation: str = ""):
    st.subheader(label)
    if explanation:
        st.caption(explanation)


def metric_strip(items: list[tuple[str, str, str | None]]):
    cols = st.columns(len(items))
    for col, (label, value, note) in zip(cols, items):
        col.metric(label, value, help=note)


def styled(fig, height: int = 380):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(16,37,58,0.09)", zeroline=False)
    return fig


def chart(fig, height: int = 380):
    """Show chart-level zoom, reset, and PNG export without hijacking page scroll.

    Scrolling remains normal. To zoom into the actual graph, the visitor
    deliberately selects Zoom on Plotly's toolbar; accidental drag-zoom is off.
    All charts retain the original plots and data from their calling pages.
    """
    fig = styled(fig, height=height)
    fig.update_layout(dragmode=False)
    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "scrollZoom": False,
            "displayModeBar": True,
            "displaylogo": False,
            "doubleClick": "reset",
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
            "toImageButtonOptions": {
                "format": "png",
                "filename": "LoanQuality_Lab_chart",
                "scale": 2,
            },
        },
    )


def actual_scores() -> pd.DataFrame | None:
    return csv_data("fdic_final_test_metrics.csv")


def test_observations() -> pd.DataFrame | None:
    data = csv_data("fdic_test_predictions.csv")
    if data is not None and "REPDTE" in data:
        data["REPDTE"] = pd.to_datetime(data["REPDTE"])
    return data


def note_missing(name: str):
    st.warning(f"The dataset `{name}` was not found. Add it to `app_data/` and redeploy.")


def source_notice():
    st.caption(
        "Independent university research · Source: FDIC BankFind · "
        "Not an FDIC product or a validated regulatory warning system"
    )
