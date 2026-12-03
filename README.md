# LoanQuality Lab — US Bank Loan-Quality Forecasting

**Independent university coursework project** | FDIC BankFind Suite | Quarterly US bank data, 2020–2025

LoanQuality Lab is an interactive banking analytics and one-quarter-ahead forecasting workbench. It compares simple loan-quality persistence with three supervised regression algorithms, and explains the limitations of the forecasts. **This is independent research, not an FDIC product, bank rating or regulatory early-warning service.**

## Research question

Can historical bank loan quality and financial characteristics improve one-quarter-ahead forecasts of the percentage of loans that are noncurrent, beyond predicting that next quarter's ratio will equal the current ratio?

- **Source:** [FDIC BankFind Suite API](https://api.fdic.gov/banks/docs/), using quarterly bank financial observations; no Kaggle dataset.
- **Unit of observation:** One bank in one reporting quarter, identified by `CERT` and `REPDTE`.
- **Target:** `target_next_nclnlsr`, the **next-quarter noncurrent-loan ratio**, measured in percentage points.
- **Original historical observations:** 114,795 across 24 reporting quarters and 5,242 banks.
- **Forecastable bank-quarter pairs:** 109,553, after excluding observations without an observed following-quarter target.
- **Evaluation partitions:** 73,275 training observations (target years through 2023), 18,390 validation (2024), 17,888 held-out test (2025).

## Main results

The primary selection criterion was mean absolute error (MAE) on 2024 validation outcomes. Ridge Regression, Random Forest Regression and Histogram Gradient Boosting Regression were trained and compared with a **persistence baseline**. The baseline was selected by validation MAE.

| Method | 2025 test MAE (percentage points) | 2025 test RMSE | 2025 test R² |
| --- | ---: | ---: | ---: |
| Persistence (recommended on MAE) | **0.257489** | 0.691042 | 0.742024 |
| Random Forest (best trained ML alternative) | 0.271579 | **0.687903** | **0.744363** |

The selected Random Forest used 100 trees, maximum depth 10 and minimum leaf size 10. The extension study tested additional FDIC financial indicators and retrospective annual validation, but did **not** establish a material MAE improvement over the simpler feature set. Error analysis found that neither forecasting approach reliably flags rare, sudden deterioration. These are forecasting results, **not accuracy percentages or guarantees about bank safety**.

## Interactive application

The seven-page Streamlit app covers Overview, Data Explorer, Preparation, Model Studio, Evaluation, Forecast Simulator, and Research & Limitations. The Model Studio provides **demonstration training using historical training data and 2024 validation**, whereas the Evaluation page shows the original frozen 2025 test results. The Forecast Simulator uses a trusted model trained in Notebook 03 and keeps monetary input units consistent with the FDIC's **USD thousands** convention.

**Deployed app URL:** *Add the verified Streamlit Community Cloud URL after deployment.*

### Run locally

Prerequisite: Python **3.11**, with project files and trusted `app_data/` assets available.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_app_assets.py
python scripts/verify_app_imports.py
python -m pytest -q tests/test_ml_core.py
python scripts/verify_project.py
python scripts/check_app_release.py
python -m streamlit run app.py
```

The release checker verifies the supplied assets, serialized model metadata and 2025 metric consistency. A **PASS is a smoke test**, not proof that every notebook can be rerun on a new machine or that the live FDIC API will always be available.

For native dependency locking, the supplied `pyproject.toml` mirrors `requirements.txt`. Generate and verify a lock on a compatible machine:

```bash
python -m pip install uv
uv lock
uv lock --check
uv sync --locked
uv run python -m pytest -q tests/test_ml_core.py
uv run python scripts/check_app_release.py
```

**Do not report the lockfile as complete until `uv.lock` is actually generated and verified.** Streamlit Community Cloud chooses its own supported dependency-file precedence; keep the manifest and lock consistent.

## Notebook and folder guide

| Location | Contents |
| --- | --- |
| `notebooks/01_FDIC_Data_Acquisition.ipynb` | API acquisition, integrity checks, next-quarter targets |
| `notebooks/02_FDIC_EDA_and_Preparation.ipynb` | Summary statistics, plots, feature engineering and temporal splits |
| `notebooks/03_FDIC_Modeling_and_Evaluation.ipynb` | Three ML methods, hyperparameter selection, 2025 test and diagnostics |
| `notebooks/04_FDIC_Research_Extensions.ipynb` | Expanded FDIC variables, annual robustness, deterioration and importance |
| `app.py`, `pages/`, `app_shared.py`, `ml_core.py` | Interactive Streamlit application |
| `app_data/` | Public FDIC extracts, real evaluation CSVs, trained model and metadata needed by the app |
| `scripts/` and `tests/` | Data/release verification, model-asset preparation and unit tests |
| `data/`, `models/`, `results/` | Local historical datasets, training artifacts and research outputs; not all need to be committed for deployment |

### Reproducing the notebook workflow

1. Use Python 3.11 and install the declared dependencies.
2. Run notebooks **01 → 02 → 03 → 04** from the repository's `notebooks/` directory, keeping the project-root `data/`, `models/`, and `results/` structure.
3. Notebook 01 requires FDIC API access for a new extraction, or the existing verified raw Parquet cache. Notebook 04 optionally retrieves additional FDIC fields for its retrospective study.
4. Run `python scripts/verify_project.py` and compare the expected partition sizes and target-date assertions before interpreting outputs.

Training and data acquisition may take time and require network access. The deployed app consumes previously prepared public files and **does not retrain the published model on each visit**.

## Scientific and operational limitations

- The same banks occur in multiple quarters, so results do not establish performance on entirely unseen institutions.
- FDIC quarterly reports become available after the reporting period; predictions are retrospective after report availability, not instantaneous quarter-end information.
- Observations without a known following-quarter target are excluded from supervised evaluation.
- Extreme credit-quality changes are difficult to forecast; the model is **not a reliable deterioration alarm**.
- Expanded feature analysis was exploratory, and the 2025 test was not reused for new hyperparameter selection.
- Only load the `.joblib` model generated and trusted within this project; pickle/joblib deserialization is unsafe for untrusted files.

## Academic originality, attribution and licensing

This is an independent academic implementation using public FDIC banking information and open-source Python libraries. The application does not represent or speak for the FDIC. See notebook Markdown and the written report for research sources and detailed methodological rationale. The repository's existing `LICENSE` governs the original source code; public FDIC data remain subject to their respective source terms and attribution.
