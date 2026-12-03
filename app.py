"""LoanQuality Lab — independently reproducible multipage FDIC research app.

Run from the repository root: python -m streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from app_shared import ROOT, source_notice

st.set_page_config(
    page_title="LoanQuality Lab | FDIC Bank-Quarter Research",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = ROOT / "assets" / "theme.css"
st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Streamlit's built-in sidebar navigation always precedes custom sidebar content.
# Hide that menu and render official page links below our brand, so every page
# has the same clear visual hierarchy and the active link remains identifiable.
pages = {
    "Research": [
        st.Page("pages/01_overview.py", title="Overview", default=True, url_path="overview"),
        st.Page("pages/02_explorer.py", title="Data explorer", url_path="explore"),
        st.Page("pages/03_preparation.py", title="Preparation", url_path="preparation"),
    ],
    "Modelling": [
        st.Page("pages/04_model_studio.py", title="Model studio", url_path="models"),
        st.Page("pages/05_evaluation.py", title="Evaluation", url_path="evaluation"),
        st.Page("pages/06_forecast.py", title="Forecast simulator", url_path="forecast"),
    ],
    "About": [
        st.Page("pages/07_methods.py", title="Research & limitations", url_path="methods"),
    ],
}
page = st.navigation(pages, position="hidden")

NAV_ICONS = {
    "Overview": ":material/space_dashboard:",
    "Data explorer": ":material/monitoring:",
    "Preparation": ":material/tune:",
    "Model studio": ":material/model_training:",
    "Evaluation": ":material/analytics:",
    "Forecast simulator": ":material/query_stats:",
    "Research & limitations": ":material/menu_book:",
}

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<span class="brand-main">LQ</span><span class="brand-accent"> / LAB</span>'
        '<div class="brand-subtitle">BANK LOAN QUALITY RESEARCH</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    for group, group_pages in pages.items():
        st.markdown(f'<div class="sidebar-group">{group}</div>', unsafe_allow_html=True)
        for destination in group_pages:
            st.page_link(
                destination,
                label=destination.title,
                icon=NAV_ICONS[destination.title],
                width="stretch",
            )
    st.markdown(
        '<p class="sidebar-footnote">Independent study · FDIC data · 2020–2025</p>',
        unsafe_allow_html=True,
    )

page.run()
source_notice()
