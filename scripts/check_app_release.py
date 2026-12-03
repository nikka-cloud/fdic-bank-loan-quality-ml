"""Check FDIC dashboard release assets without external network access.

File and arithmetic audit only. Does not unpickle the trained model, exercise
Streamlit in a browser, or prove the deployment is public/reproducible.
"""
from __future__ import annotations

import csv
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app_data"
REQUIRED = (
    "fdic_forecasting_initial.parquet",
    "fdic_train_features.parquet",
    "fdic_validation_features.parquet",
    "fdic_test_features.parquet",
    "fdic_feature_manifest.json",
    "fdic_final_test_metrics.csv",
    "fdic_validation_search.csv",
    "fdic_test_predictions.csv",
    "fdic_validation_permutation_importance.csv",
    "fdic_best_ml_pipeline.joblib",
    "fdic_model_metadata.json",
)


def main() -> int:
    failed = False
    for filename in REQUIRED:
        file = DATA / filename
        good = file.is_file() and file.stat().st_size > 0
        print(f"{'PASS' if good else 'FAIL'} {filename}")
        failed |= not good

    missing = [filename for filename in REQUIRED if not (DATA / filename).is_file()]
    if missing:
        print("\nRequired files are missing from app_data/.")
        print("Copy the bundled public data assets into app_data/; then run")
        print("python scripts/prepare_app_assets.py to copy your own saved model.")
        print("RELEASE CHECK: FAILED (missing assets)")
        return 1

    try:
        manifest = json.loads((DATA / "fdic_feature_manifest.json").read_text(encoding="utf-8"))
        metadata = json.loads((DATA / "fdic_model_metadata.json").read_text(encoding="utf-8"))
        expected_features = ["NCLNLSR", "log_assets", "deposit_asset_ratio", "lag_1_nclnlsr"]
        if manifest.get("target") != "target_next_nclnlsr":
            raise ValueError("Manifest target does not match the coursework forecast target")
        if metadata.get("target") != "target_next_nclnlsr":
            raise ValueError("Model metadata target mismatch")
        if metadata.get("feature_columns") != expected_features:
            raise ValueError("Model metadata feature order mismatch")
        reported_version = metadata.get("sklearn_version")
        if not reported_version:
            raise ValueError("Missing scikit-learn version in saved model metadata")
        try:
            installed_version = version("scikit-learn")
        except PackageNotFoundError:
            raise ValueError("scikit-learn is not installed in this Python environment")
        print(f"Scikit-learn: model {reported_version}; runtime {installed_version}")
        if installed_version != reported_version:
            raise ValueError("Model and runtime scikit-learn versions differ")

        with (DATA / "fdic_test_predictions.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            expected_columns = {"target_quarter", "target_next_nclnlsr", "NCLNLSR", "absolute_error_persistence", "absolute_error_best_ml"}
            if not expected_columns.issubset(reader.fieldnames or []):
                raise ValueError("Saved test predictions have an unexpected schema")
            count = 0
            persistence_sum = 0.0
            forest_sum = 0.0
            for row in reader:
                if not row["target_quarter"].startswith("2025Q"):
                    raise ValueError("A non-2025 target quarter entered the test data")
                count += 1
                persistence_sum += abs(float(row["target_next_nclnlsr"]) - float(row["NCLNLSR"]))
                forest_sum += float(row["absolute_error_best_ml"])
        if count != 17_888:
            raise ValueError(f"Expected 17,888 saved test predictions; found {count:,}")
        persistence_mae = persistence_sum / count
        forest_mae = forest_sum / count
        print(f"2025 test observations: {count:,}")
        print(f"Recomputed MAE (pp): persistence {persistence_mae:.6f}, trained ML {forest_mae:.6f}")
        with (DATA / "fdic_final_test_metrics.csv").open(newline="", encoding="utf-8") as handle:
            metrics = {row["method"]: float(row["MAE"]) for row in csv.DictReader(handle)}
        baseline = metrics.get("Persistence")
        trained = next((value for key, value in metrics.items() if key.startswith("Best ML")), None)
        if baseline is None or trained is None:
            raise ValueError("The frozen metric table is missing its expected model rows")
        if abs(baseline - persistence_mae) > 1e-6 or abs(trained - forest_mae) > 1e-6:
            raise ValueError("Saved metrics disagree with the underlying test predictions")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"RELEASE CHECK: FAILED ({exc})")
        return 1
    print("RELEASE CHECK: PASS (assets, metadata and held-out MAE consistency)")
    print("Still verify the trusted model loads and forecasts correctly in the real Streamlit browser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
