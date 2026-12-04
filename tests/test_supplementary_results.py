from pathlib import Path

import pandas as pd
import pytest

from supplementary_results import METHODS, QUARTERS, load_supplementary_results


@pytest.fixture
def summary(tmp_path):
    path = tmp_path / "results" / "supplementary_2025"
    path.mkdir(parents=True)
    values = dict(zip(METHODS, (.25, .27, .28, .29)))
    metrics = pd.DataFrame([
        {"method": name, "MAE": value, "RMSE": .7, "R2": .74,
         "evaluation_status": "original frozen" if name in ("Persistence", "Random Forest") else "supplementary; fixed 2024 settings",
         "below_0": 9 if name == "Histogram Gradient Boosting" else 0, "above_100": 0}
        for name, value in values.items()
    ])
    metrics.to_csv(path / "all_models_test_metrics.csv", index=False)
    pd.DataFrame({"target_quarter": QUARTERS, **{name: [value] * 4 for name, value in values.items()}}).to_csv(path / "all_models_quarterly_mae.csv", index=False)
    frozen = metrics.loc[metrics.method.isin(["Persistence", "Random Forest"]), ["method", "MAE", "RMSE", "R2"]].copy()
    frozen.loc[frozen.method.eq("Random Forest"), "method"] = "Best ML (chosen on 2024): Random Forest"
    obs = pd.DataFrame({"target_quarter": [q for q in QUARTERS for _ in range(4472)], "absolute_error_persistence": .25, "absolute_error_best_ml": .28})
    return tmp_path, path, frozen, obs


def test_valid_summary(summary):
    root, _, frozen, obs = summary
    m, q = load_supplementary_results(root, frozen, obs)
    assert tuple(m.method) == METHODS
    assert q.target_quarter.tolist() == QUARTERS
    assert m.loc[m.method.eq("Histogram Gradient Boosting"), "below_0"].item() == 9


def test_frozen_metric_change_rejected(summary):
    root, path, frozen, obs = summary
    p = path / "all_models_test_metrics.csv"
    m = pd.read_csv(p)
    m.loc[m.method.eq("Persistence"), "RMSE"] = .8
    m.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Original frozen metrics changed"):
        load_supplementary_results(root, frozen, obs)


def test_quarterly_change_rejected(summary):
    root, path, frozen, obs = summary
    p = path / "all_models_quarterly_mae.csv"
    q = pd.read_csv(p)
    q.loc[0, "Ridge"] = .9
    q.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Quarterly and overall MAE disagree"):
        load_supplementary_results(root, frozen, obs)


def test_provenance_change_rejected(summary):
    root, path, frozen, obs = summary
    p = path / "all_models_test_metrics.csv"
    m = pd.read_csv(p)
    m.loc[m.method.eq("Ridge"), "evaluation_status"] = "original frozen"
    m.to_csv(p, index=False)
    with pytest.raises(ValueError, match="provenance"):
        load_supplementary_results(root, frozen, obs)
