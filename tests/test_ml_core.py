"""Cheap, executable checks for formulas and evaluation boundaries."""
import numpy as np
import pandas as pd
import pytest

from ml_core import CORE_FEATURES, TARGET, make_pipeline, preview_financial_features, scores, deterioration_stats, usd_thousands_label, assess_scenario


def test_financial_transformations_and_missing_lag():
    row = preview_financial_features(.75, 350000, 280000, None)
    assert list(row.columns) == CORE_FEATURES
    assert row.iloc[0]["deposit_asset_ratio"] == pytest.approx(.8)
    assert row.iloc[0]["log_assets"] == pytest.approx(np.log1p(350000))
    assert pd.isna(row.iloc[0]["lag_1_nclnlsr"])


def test_rejects_nonsensical_inputs():
    with pytest.raises(ValueError):
        preview_financial_features(.5, 0, 100, .4)
    with pytest.raises(ValueError):
        preview_financial_features(101, 100, 100, .4)


def test_metrics_and_event_diagnostics():
    observed = [1.0, 2.0]
    pred = [1.5, 2.5]
    assert scores(observed, pred)["MAE"] == pytest.approx(.5)
    df = pd.DataFrame({"NCLNLSR": [0, 0], TARGET: [1.2, .5], "pred": [1.4, .4]})
    stats = deterioration_stats(df, "pred", threshold=1.0)
    assert stats["actual_events"] == 1
    assert stats["true_positives"] == 1


def test_small_ridge_pipeline_with_missing_lag():
    rng = np.random.default_rng(42)
    n = 90
    frame = pd.DataFrame({
        "NCLNLSR": rng.uniform(0, 2, n),
        "log_assets": rng.uniform(10, 15, n),
        "deposit_asset_ratio": rng.uniform(.3, .9, n),
        "lag_1_nclnlsr": rng.uniform(0, 2, n),
    })
    frame.loc[frame.index[:8], "lag_1_nclnlsr"] = np.nan
    y = frame["NCLNLSR"] + 0.1
    estimator = make_pipeline("Ridge", {"alpha": 1.0})
    estimator.fit(frame, y)
    pred = estimator.predict(frame.head(3))
    assert np.isfinite(pred).all()


def test_usd_thousands_presentation_not_unit_conversion():
    assert usd_thousands_label(350000).startswith("$350.00 million")
    assert usd_thousands_label(280000).startswith("$280.00 million")
    # Keeping the FDIC units inside the model ensures consistent features.
    sample = preview_financial_features(.9, 350000, 280000, .75)
    assert sample.loc[0, "deposit_asset_ratio"] == pytest.approx(.8)


def test_extreme_deposit_scenario_is_blocked():
    level, message = assess_scenario(350000, 276665650)
    assert level == "block"
    assert "USD thousands" in message
    assert assess_scenario(350000, 280000)[0] == "ok"
    assert assess_scenario(350000, 370000)[0] == "warn"


def test_deterioration_flags_distinguish_true_and_false_alerts():
    # Two actual deteriorations, three positive flags, one correctly identified.
    panel = pd.DataFrame({
        "NCLNLSR": [0.5, 0.5, 0.5, 0.5],
        TARGET: [2.0, 1.8, 0.6, 0.6],
        "forecast": [1.8, 0.7, 1.6, 1.7],
    })
    measured = deterioration_stats(panel, "forecast", threshold=1.0)
    assert measured["actual_events"] == 2
    assert measured["flagged_events"] == 3
    assert measured["true_positives"] == 1
    assert measured["false_positives"] == 2
    assert measured["event_recall"] == pytest.approx(0.5)

    # A persistence forecast cannot predict a strict positive change.
    panel["persistence"] = panel["NCLNLSR"]
    baseline = deterioration_stats(panel, "persistence", threshold=1.0)
    assert baseline["flagged_events"] == 0
    assert baseline["event_recall"] == 0
