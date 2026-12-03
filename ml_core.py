"""Pure modelling utilities shared by the dashboard and its tests.

No Streamlit dependency: the original experiment can be reviewed independently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CORE_FEATURES = ["NCLNLSR", "log_assets", "deposit_asset_ratio", "lag_1_nclnlsr"]
TARGET = "target_next_nclnlsr"


def make_pipeline(name: str, params: dict | None = None) -> Pipeline:
    """Fresh, leakage-safe pipeline; fit only on historical training observations."""
    params = dict(params or {})
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    if name == "Ridge":
        return Pipeline([
            ("imputer", imputer),
            ("scaler", StandardScaler()),
            ("model", Ridge(**params)),
        ])
    if name == "Random Forest":
        estimator = RandomForestRegressor(random_state=42, n_jobs=1, **params)
    elif name == "Histogram Gradient Boosting":
        estimator = HistGradientBoostingRegressor(
            random_state=42,
            early_stopping=False,
            min_samples_leaf=40,
            **params,
        )
    else:
        raise ValueError(f"Unknown estimator: {name}")
    return Pipeline([("imputer", imputer), ("model", estimator)])


def scores(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if not len(y_true) or len(y_true) != len(y_pred) or not np.isfinite(y_pred).all():
        raise ValueError("Predictions must be finite and match the observed outcomes.")
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def preview_financial_features(
    current_ratio: float,
    asset_reported: float,
    deposits_reported: float,
    previous_ratio: float | None,
) -> pd.DataFrame:
    """Transform one current-quarter observation exactly as Notebook 02 did.

    Assets and deposits must use consistent FDIC reporting units.
    This function never accepts an actual next-quarter target as input.
    """
    if not 0 <= current_ratio <= 100:
        raise ValueError("Current noncurrent-loan ratio must lie within 0–100%.")
    if asset_reported <= 0 or deposits_reported < 0:
        raise ValueError("Assets must be positive and deposits nonnegative.")
    if previous_ratio is not None and not 0 <= previous_ratio <= 100:
        raise ValueError("Previous ratio must lie within 0–100%.")
    return pd.DataFrame([{
        "NCLNLSR": float(current_ratio),
        "log_assets": float(np.log1p(asset_reported)),
        "deposit_asset_ratio": float(deposits_reported / asset_reported),
        "lag_1_nclnlsr": np.nan if previous_ratio is None else float(previous_ratio),
    }])


def deterioration_stats(df: pd.DataFrame, prediction_col: str, threshold: float = 1.0) -> dict:
    """Descriptive event detection using the already-frozen numerical forecasts."""
    required = {"NCLNLSR", TARGET, prediction_col}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
    actual = (df[TARGET] - df["NCLNLSR"]) >= threshold
    predicted = (df[prediction_col] - df["NCLNLSR"]) >= threshold
    detected = int((actual & predicted).sum())
    n_events = int(actual.sum())
    n_flagged = int(predicted.sum())
    # A flagged event is not necessarily a correct alert: distinguish
    # true positives from false positives for honest interpretation.
    return {
        "actual_events": n_events,
        "flagged_events": n_flagged,
        "true_positives": detected,
        "false_positives": n_flagged - detected,
        "event_recall": float(detected / n_events) if n_events else float("nan"),
    }


def usd_thousands_label(reported_value: float) -> str:
    """Human-readable USD equivalent of an FDIC monetary value in $000s.

    Input and model feature units remain unchanged; presentation only.
    """
    dollars = float(reported_value) * 1000.0
    if abs(dollars) >= 1_000_000_000:
        return f"${dollars / 1_000_000_000:,.2f} billion"
    if abs(dollars) >= 1_000_000:
        return f"${dollars / 1_000_000:,.2f} million"
    return f"${dollars:,.0f}"


def assess_scenario(assets_thousands: float, deposits_thousands: float) -> tuple[str, str]:
    """Flag out-of-distribution balance sheets in the interactive simulator.

    The 1.10 cutoff is a pragmatic UI safety bound above the roughly 1.071
    maximum observed in our earlier >1 deposit/asset audit, not a banking law.
    Historical rows and the saved model are never modified by this rule.
    """
    if assets_thousands <= 0 or deposits_thousands < 0:
        return "block", "Assets must be positive and deposits nonnegative."
    ratio = deposits_thousands / assets_thousands
    if ratio > 1.10:
        return (
            "block",
            f"Deposits are {ratio:.2f} times assets ({ratio:.1%}). "
            "This is far outside the funding ratios investigated in our study. "
            "Check the values and make sure **both** are entered in USD thousands. "
            "The simulator does not issue an ML prediction for this scenario.",
        )
    if ratio > 1.0:
        return (
            "warn",
            f"Deposits are {ratio:.1%} of assets. Similar unusual cases existed "
            "in the research data, but this input deserves verification before interpretation.",
        )
    return "ok", ""
