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

| Method | 2025 test MAE (pp) | RMSE (pp) | R² | Evaluation |
| --- | ---: | ---: | ---: | --- |
| Persistence | **0.257489** | 0.691042 | 0.742024 | Original frozen |
| Ridge | 0.270684 | **0.678559** | **0.751260** | Supplementary, fixed 2024 settings |
| Random Forest | 0.271579 | 0.687903 | 0.744363 | Original frozen |
| Histogram Gradient Boosting | 0.275986 | 0.704269 | 0.732054 | Supplementary, fixed 2024 settings |

Persistence remains the validation-selected recommendation. Random Forest (100 trees, depth 10, minimum leaf size 10) remains the original validation-selected trained alternative and deployed model. Ridge (alpha 0.1) and boosting (learning rate 0.10, 150 iterations, maximum 15 leaves, minimum leaf size 40, early stopping disabled) were evaluated subsequently using the saved 2024 settings, refitted on 91,665 development observations. The same 17,888 2025 outcomes were used; no 2025 retuning or reselection took place. Ridge's lower test RMSE and higher R² do not change the original selection. Boosting produced nine negative predictions; raw metrics were retained without clipping.

The extension study did not establish a material MAE improvement from additional FDIC financial indicators. The original Persistence/Random Forest event diagnostics found poor detection of sudden deterioration. These are forecasting results, not accuracy percentages or guarantees about bank safety.

See [supplementary results](results/supplementary_2025/) for the committed summary tables and figures. The original `app_data/` metrics and model are unchanged.

## Interactive application

The seven-page Streamlit app covers Overview, Data Explorer, Preparation, Model Studio, Evaluation, Forecast Simulator, and Research & Limitations. The Model Studio provides **demonstration training using historical training data and 2024 validation**, whereas the Evaluation page shows the four-method comparison and clearly labelled original frozen diagnostics. The Forecast Simulator uses a trusted model trained in Notebook 03 and keeps monetary input units consistent with the FDIC's **USD thousands** convention.

**Deployed app URL:** https://loanquality-lab.streamlit.app/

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

The project includes a native `uv.lock`. Locked application installation and the original release checks were verified locally. Use Python 3.11 and a compatible `uv` installation:

```bash
python -m pip install uv
uv lock --check
uv sync --locked
uv run python scripts/verify_app_imports.py
uv run python -m pytest -q
uv run python scripts/check_app_release.py
uv run python -m streamlit run app.py
```

The application lock was tested, but independent end-to-end execution of every notebook in a fresh environment has not been established. The lockfile and original model version should remain unchanged for the published experiment.

## Notebook and folder guide

| Location | Contents |
| --- | --- |
| `notebooks/01_FDIC_Data_Acquisition.ipynb` | API acquisition, integrity checks, next-quarter targets |
| `notebooks/02_FDIC_EDA_and_Preparation.ipynb` | Summary statistics, plots, feature engineering and temporal splits |
| `notebooks/03_FDIC_Modeling_and_Evaluation.ipynb` | Three ML methods, hyperparameter selection, 2025 test and diagnostics |
| `notebooks/04_FDIC_Research_Extensions.ipynb` | Expanded FDIC variables, annual robustness, deterioration and importance |
| `notebooks/05_FDIC_Supplementary_Test_Comparison.ipynb` | Fixed-configuration supplementary test comparison |
| `app.py`, `pages/`, `app_shared.py`, `ml_core.py`, `supplementary_results.py` | Interactive Streamlit application and read-only summary checks |
| `app_data/` | Public FDIC extracts, real evaluation CSVs, trained model and metadata needed by the app |
| `scripts/` and `tests/` | Data/release verification, model-asset preparation and unit tests |
| `data/`, `models/`, `results/` | Local historical datasets, training artifacts and research outputs; not all need to be committed for deployment |

### Reproducing the notebook workflow

1. Use Python 3.11 and install the declared dependencies.
2. Run notebooks **01 → 02 → 03 → 04 → 05** from the repository's `notebooks/` directory, keeping the project-root `data/`, `models/`, and `results/` structure.
3. Notebook 01 requires FDIC API access for a new extraction, or the existing verified raw Parquet cache. Notebook 04 optionally retrieves additional FDIC fields for its retrospective study.
4. Run `python scripts/verify_project.py` and compare the expected partition sizes and target-date assertions before interpreting outputs.

Notebook 05 (or `uv run python scripts/supplementary_2025.py` from the root) uses the bundled `app_data/` inputs and writes separate supplementary outputs. It does not replace the original model or test metrics.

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
