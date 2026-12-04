"""Read-only checks for the committed four-method evaluation summaries."""
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("Persistence", "Ridge", "Random Forest", "Histogram Gradient Boosting")
MODEL_COLORS = dict(zip(METHODS, ("#007F7B", "#66778B", "#C08A43", "#52699A")))
METRICS = ["MAE", "RMSE", "R2"]
QUARTERS = [f"2025Q{i}" for i in range(1, 5)]


def load_supplementary_results(root: Path, frozen: pd.DataFrame, observations: pd.DataFrame):
    """Return checked summaries; never train models or alter original artifacts.

    Ridge/boosting summaries are read from the committed supplementary script outputs.
    Their prediction-level CSV is not committed; we check their aggregate
    consistency, not independently recalculate their individual predictions.
    """
    path = Path(root) / "results" / "supplementary_2025"
    m = pd.read_csv(path / "all_models_test_metrics.csv")
    q = pd.read_csv(path / "all_models_quarterly_mae.csv")
    needed = {"method", *METRICS, "evaluation_status", "below_0", "above_100"}
    if not needed.issubset(m.columns) or set(m.method) != set(METHODS) or len(m) != 4:
        raise ValueError("Unexpected four-method metric table")
    if not {"target_quarter", *METHODS}.issubset(q.columns) or set(q.target_quarter) != set(QUARTERS) or len(q) != 4:
        raise ValueError("Unexpected quarterly summary")
    m = m.set_index("method").loc[list(METHODS)].reset_index()
    q = q.set_index("target_quarter").loc[QUARTERS].reset_index()
    for col in [*METRICS, "below_0", "above_100"]:
        m[col] = pd.to_numeric(m[col], errors="raise")
    for col in METHODS:
        q[col] = pd.to_numeric(q[col], errors="raise")
    if not np.isfinite(m[[*METRICS, "below_0", "above_100"]].to_numpy(dtype=float)).all() or not np.isfinite(q[list(METHODS)].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite summary values")
    if (m[["MAE", "RMSE", "below_0", "above_100"]] < 0).any().any() or (q[list(METHODS)] < 0).any().any():
        raise ValueError("Negative error or prediction count")
    counts = m[["below_0", "above_100"]].to_numpy(dtype=float)
    if not np.equal(counts, np.floor(counts)).all() or (counts.sum(axis=1) > 17888).any():
        raise ValueError("Invalid out-of-range prediction count")
    if len(observations) != 17888 or set(observations.target_quarter) != set(QUARTERS):
        raise ValueError("Original test observations do not match the expected 2025 panel")
    original = frozen.set_index("method")
    original_names = {"Persistence": "Persistence", "Random Forest": "Best ML (chosen on 2024): Random Forest"}
    by_method = m.set_index("method")
    for method in METHODS:
        expected = "original frozen" if method in original_names else "supplementary; fixed 2024 settings"
        if by_method.loc[method, "evaluation_status"] != expected:
            raise ValueError(f"Unexpected evaluation provenance for {method}")
    for method, old in original_names.items():
        if not np.allclose(by_method.loc[method, METRICS].to_numpy(dtype=float), original.loc[old, METRICS].to_numpy(dtype=float), rtol=0, atol=1e-9):
            raise ValueError(f"Original frozen metrics changed: {method}")
    grouped = observations.groupby("target_quarter")
    q_indexed = q.set_index("target_quarter")
    for method, col in (("Persistence", "absolute_error_persistence"), ("Random Forest", "absolute_error_best_ml")):
        if not np.allclose(q_indexed[method], grouped[col].mean().reindex(QUARTERS), rtol=0, atol=1e-9):
            raise ValueError(f"Original quarterly errors changed: {method}")
    weights = grouped.size().reindex(QUARTERS).to_numpy(dtype=float)
    for method in METHODS:
        if not np.isclose(np.average(q_indexed[method], weights=weights), by_method.loc[method, "MAE"], rtol=0, atol=1e-9):
            raise ValueError(f"Quarterly and overall MAE disagree: {method}")
    return m, q
