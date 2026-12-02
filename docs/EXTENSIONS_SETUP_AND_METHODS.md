# FDIC research extensions — 2 December 2026

## Exactly what was added

- `notebooks/04_FDIC_Research_Extensions.ipynb`: entirely separate notebook; does not replace or edit Notebooks 01–03.
- `scripts/verify_project.py`: read-only integrity check for saved development/test features.
- `pyproject.toml`: canonical dependency manifest; includes Streamlit for 3 December dashboard work.

## Run order

1. Make sure Notebooks 01–03 have saved `data/processed/fdic_{train,validation,test}_features.parquet`, `data/processed/fdic_feature_manifest.json`, and `results/fdic_test_predictions.csv`.
2. Back up any existing `pyproject.toml` before copying ours. Never replace an existing project file without examining the differences.
3. Copy `notebooks/04_FDIC_Research_Extensions.ipynb` and `scripts/verify_project.py` into your Git repo. Run `python scripts/verify_project.py`.
4. If no expanded FDIC raw extract exists, leave `FETCH_EXPANDED_IF_MISSING = True` in Notebook 04 and run it with internet access. It downloads **24 quarters**, verifies pages and saves `data/raw/fdic_financials_2020_2025_expanded.parquet`.
5. From PyCharm's project root, restart the Notebook 04 kernel and **Run All**. Review each printed audit result and plot. First acquisition can be slow because it requires 24 quarterly queries with pagination. Later runs read the cache.
6. The new tables and figures are written to `results/extensions/`. The original Notebook 03 saved final model and 2025 scores are unchanged.
7. Run `git status --short`, `git diff --check` and inspect the notebooks/results. Commit **only verified and useful source artifacts**. Do not blindly `git add .` or commit large raw Parquet files that are ignored intentionally.

## Model-selection integrity

- Notebook 03 previously exposed 2025 performance. Thus **2025 is not a new untouched final test for any model introduced after that inspection**.
- Four expanding-window validation folds evaluate target years 2021, 2022, 2023 and 2024, with fitting restricted to earlier target years.
- Hyperparameters are fixed to provide an auditable robustness experiment; RF settings are informed by the already-run Notebook 03, so early-year folds are retrospective stability diagnostics, **not fully prospective parameter selection**.
- Core vs expanded Random Forest predictions are compared on exactly the **same bank-quarter outcomes**.
- The new financial predictors are gated by **2020-only** missingness and variability, not by the later validation outcome.
- All post-hoc 2025 deterioration checks use the *already saved* predictions from Notebook 03; nothing is refitted based on 2025.

## Additional FDIC financial fields and rationale

| Raw FDIC field | Engineered representation | Financial interpretation |
|---|---|---|
| `EQ` | `EQ / ASSET` | Equity capitalization |
| `LNLSNET` | `LNLSNET / ASSET` | Loans net of allowances relative to assets |
| `ROA` | original reported percent | Profitability on assets |
| `NIMY` | original reported percent | Net interest margin, often YTD/annualized |
| `NTLNLSR` | original reported percent | Net charge-off rate; often YTD/annualized |

This is not evidence of predictive usefulness until the expansion passes coverage tests **and** its validation scores are compared.

## Dependency locking and reproducibility

`pyproject.toml` is the **canonical** manifest. A native `uv.lock` is **not included** because the source environment here cannot resolve online dependencies, and an invented lockfile would be invalid.

On macOS, once `uv` is installed (`https://docs.astral.sh/uv/getting-started/installation/`):

```bash
cd /Users/macstore/Documents/fdic-bank-loan-quality-ml
uv lock
git add pyproject.toml uv.lock
```

`uv lock` resolves a reproducible native lock without needing to replace the installed PyCharm kernel. To use the lock in a **fresh, isolated environment** (not your current coursework `.venv`), run `uv sync --locked` after backing up/confidently selecting an environment. Do not casually run `uv sync` against your working project `.venv` before submission, as it can modify package versions.

For Streamlit Community Cloud on 3 December, the lock and `pyproject.toml` may be sufficient depending on deployment settings; alternatively export pinned requirements from the lock using `uv export --format requirements-txt --output-file requirements.txt` (keep only one primary dependency source in documentation).

Check dependency health: `python -m pip check`. Keep **Python 3.11** consistent in README/deployment.

## Documentation and sources

- FDIC BankFind API: https://api.fdic.gov/banks/docs
- scikit-learn cross-validation (time series): https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html
- Correlated feature limitation: https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html

## Future deployment boundary

The validated **production recommendation from Notebook 03** remains persistence under MAE. Notebook 04 is a research extension and must **not silently replace** `models/fdic_best_ml_pipeline.joblib` or claim new final test scores. Tomorrow's app should explain both the default persistence and optional trained-ML inference and use fitted pipelines, not scale raw inputs by hand.

## Extra quality control added during review

The expanded `ASSET` values are checked against assets reconstructed from the original `log_assets` column. If more than 1% of matched observations differ by over 1%, the extension **stops rather than presenting a misleading mixed-vintage ablation**. Review the FDIC extracts and historical revisions before rerunning or relaxing this threshold. This threshold is an audit stop condition, not a statistical claim that any particular difference is invalid. The acquisition code accepts FDIC dates represented in either compact or ISO date format.

## Practical marking coverage

See `docs/PRACTICAL_RUBRIC_AUDIT.md` for an honest A–H evidence map, including what remains missing for Streamlit, weekly history and native locking.
