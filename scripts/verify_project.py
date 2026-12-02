"""Read-only smoke audit for the FDIC coursework artifacts.

Usage from the repository root: python scripts/verify_project.py
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "processed"
manifest_path = FOLDER / "fdic_feature_manifest.json"
REQUIRED = {"CERT", "REPDTE", "target_quarter", "target_next_nclnlsr",
            "NCLNLSR", "log_assets", "deposit_asset_ratio", "lag_1_nclnlsr"}
expected_year = {"train": (2020, 2023), "validation": (2024, 2024),
                 "test": (2025, 2025)}
expected_counts = {"train": 73275, "validation": 18390, "test": 17888}

def main():
    errors = []
    if not manifest_path.exists():
        errors.append("Missing feature manifest: run Notebook 02")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("target") != "target_next_nclnlsr":
            errors.append("Unexpected target name in manifest")
    for name, years in expected_year.items():
        path = FOLDER / f"fdic_{name}_features.parquet"
        if not path.exists():
            errors.append(f"Missing {path}")
            continue
        table = pd.read_parquet(path)
        missing = REQUIRED - set(table.columns)
        if missing:
            errors.append(f"{name}: missing fields: {sorted(missing)}")
            continue
        dates = pd.to_datetime(table["REPDTE"])
        predicted_q = dates.dt.to_period("Q") + 1
        if not table["target_quarter"].astype(str).eq(predicted_q.astype(str)).all():
            errors.append(f"{name}: target quarter mismatch")
        if not predicted_q.dt.year.between(*years).all():
            errors.append(f"{name}: target dates outside {years}")
        if table.duplicated(["CERT", "REPDTE"]).any():
            errors.append(f"{name}: repeated bank-quarter identifier")
        if not np.isfinite(pd.to_numeric(table["target_next_nclnlsr"])).all():
            errors.append(f"{name}: invalid target values")
        if len(table) != expected_counts[name]:
            errors.append(f"{name}: changed row count {len(table)} (expected {expected_counts[name]})")
        print(f"{name}: {len(table):,} rows; target years {predicted_q.dt.year.min()}–{predicted_q.dt.year.max()}")
    if errors:
        print("\nFAILED CHECKS:")
        for item in errors:
            print(" -", item)
        return 1
    print("\nPASS: partition sizes, target dates, duplicate keys and manifest")
    print("Note: this smoke test does not prove model accuracy or live API reproducibility.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
