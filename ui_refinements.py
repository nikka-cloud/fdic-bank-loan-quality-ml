"""Presentation-only utilities for LoanQuality Lab; no model or data mutations."""
import math
import pandas as pd
import plotly.express as px

RANGE_MODES = ("Adaptive · filtered data", "Focused · ordinary ratios", "Full · dataset range")


def display_limits(view, source, target, mode):
    """Shared zero-based scatter axes and histogram range; always positive.

    Focused is explicitly a zoom; adaptive covers every filtered observation;
    full uses the entire available source's observed range. No values are changed.
    """
    if mode not in RANGE_MODES:
        raise ValueError(f"Unknown display mode: {mode}")
    if mode == RANGE_MODES[1]:
        return 10.0, 5.0
    frame = source if mode == RANGE_MODES[2] else view
    def upper(columns):
        values = [float(frame[c].max()) for c in columns]
        maximum = max([v for v in values if math.isfinite(v)] + [0.0])
        return max(1.0, math.ceil(maximum * 1.04))
    return upper([target]), upper(["NCLNLSR", target])


def visible_plot_rows(view, target, histogram_max, scatter_max):
    """Return only display-window rows; keep the original filtered data intact."""
    hist = view.loc[view[target].between(0, histogram_max)]
    scatter = view.loc[view["NCLNLSR"].between(0, scatter_max) & view[target].between(0, scatter_max)]
    return hist, scatter


def performance_bar(comparison, metric, colors):
    """Rank by the displayed metric, retaining consistent algorithm colours."""
    if metric not in ("MAE", "RMSE", "R2"):
        raise ValueError(f"Unsupported metric: {metric}")
    ordered = comparison.sort_values(metric, ascending=metric != "R2", kind="stable").copy()
    ordered["display_method"] = ordered["method"].replace({"Histogram Gradient Boosting": "Histogram Boosting"})
    order = ordered["display_method"].tolist()
    fig = px.bar(ordered, x=metric, y="display_method", color="method", orientation="h",
                 color_discrete_map=colors, text=metric, category_orders={"display_method": order},
                 labels={"display_method": "Method", "method": "Method", metric: "R²" if metric == "R2" else f"{metric} (pp)"})
    fig.update_traces(texttemplate="%{x:.5f}", textposition="outside", cliponaxis=False,
                      hovertemplate="%{fullData.name}<br>%{x:.6f}<extra></extra>")
    low, high = float(ordered[metric].min()), float(ordered[metric].max())
    span = max(high - min(0.0, low), 0.01)
    fig.update_xaxes(range=[min(0.0, low) - (span * .12 if low < 0 else 0), max(0.0, high) + span * .22])
    fig.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed", title=None)
    fig.update_layout(showlegend=False, bargap=.38)
    return fig
