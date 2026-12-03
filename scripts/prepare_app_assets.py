"""Copy *our own* saved Notebook 03 model artifacts to deployed app assets.

Do not unpickle artifacts obtained from third-party websites or uploads.
"""
from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app_data"
DATA.mkdir(parents=True, exist_ok=True)

for filename in ("fdic_best_ml_pipeline.joblib", "fdic_model_metadata.json"):
    src = ROOT / "models" / filename
    dest = DATA / filename
    if src.is_file():
        shutil.copy2(src, dest)
        print(f"COPIED: {src.relative_to(ROOT)} -> {dest.relative_to(ROOT)}")
    elif dest.is_file():
        print(f"PRESENT: {dest.relative_to(ROOT)}")
    else:
        print(f"MISSING: {src}  (Run Notebook 03 on your Mac and save it)")

meta = DATA / "fdic_model_metadata.json"
if meta.exists():
    data = json.loads(meta.read_text(encoding="utf-8"))
    assert data.get("target") == "target_next_nclnlsr"
    assert data.get("feature_columns") == [
        "NCLNLSR", "log_assets", "deposit_asset_ratio", "lag_1_nclnlsr"
    ], "Unexpected feature set. Inspect original model metadata before deployment."
    print("Metadata algorithm:", data.get("best_ml_algorithm"))
    print("Model trained with scikit-learn:", data.get("sklearn_version"))
print("Ready for next step: python scripts/check_app_release.py")
