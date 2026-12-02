# FDIC coursework — practical rubric audit (2 December 2026)

This is an **evidence map**, not a prediction of awarded marks. It distinguishes what was executed in the student's original project from new research-extension code, which must be run locally on the real FDIC data before its findings can be reported.

| Practical item | Available | Evidence / what the assessor should be able to find | Remaining action |
|---|---:|---|---|
| A. Data loading | 5 | Notebook 01: FDIC API, 24-quarter source panel, pagination, record validation, saved Parquet; 109,553 verified adjacent-quarter targets | Run/inspect a clean acquisition path, confirm data provenance and licensing; inspect the optional expanded bank-quarter join in Notebook 04 |
| B. EDA | 10 | Notebook 02: descriptive statistics, Pearson matrix, histogram, scatter/box plots, time trend, bank-size and skewness discussion | Make sure every plot has units and written interpretation; avoid claiming all outliers are errors |
| C. Preparation | 10 | Notebook 02: duplicate and validity audits, 5,189 unavailable historical lags, train-fitted imputation, train-fitted scaling for linear model, log assets and financial ratios, chronological 73,275/18,390/17,888 partition | Confirm 72 deposits/assets >1 records are investigated without arbitrary deletion; verify pipeline inference in deployment |
| D. Training | 10 | Notebook 03: Ridge, Random Forest and histogram gradient boosting, fixed seed, 22 ML candidate evaluations, persistence reference | Record candidate parameters and why the compact search was appropriate; avoid post-test re-tuning |
| E. Evaluation | 10 | Notebook 03: validation-based selection, MAE/RMSE/R² on 2025, quarter and risk-band breakdowns, feature permutation, bank-level paired bootstrap; Notebook 04 adds historical rolling checks | Run extension on real FDIC files, inspect errors for large deterioration, keep 2025 as previously viewed—not untouched for new experiments |
| F. Deployment | 10 | No verified working multipage Streamlit app or URL yet | 3 December: multipage data exploration, preprocessing explanations, trained ML versus persistence inference, evaluation charts; host/test public link |
| G. Version control | 5 | Previous history includes genuine 2026-12-02 commit `3a2427a` and earlier commits; reports and source files can be linked | Verify MIT/Apache LICENSE and README; weekly history cannot be manufactured retroactively; commit genuine new milestones |
| H. Reproducibility | 5 | Executable notebooks, feature JSON manifest, exported fitted model; this package supplies `pyproject.toml` and `scripts/verify_project.py` | Generate real **`uv.lock`** on macOS with `uv lock`; test `uv sync --locked` in a clean environment; document commands. Do not claim `uv.lock` exists until it does |

## What not to claim

- Three algorithms **were** trained and compared, but none beat persistence on the pre-selected MAE criterion. A complex-model victory is **not** required by the rubric.
- FDIC's initial core fields had no missing values; historical lag **does** have missing entries. Missing-data treatment was therefore relevant.
- Notebook 04's expanded-feature results are **not known** until the complete API extraction is run with a valid join and historical coverage audit.
- A historic robustness experiment using 2020–2024 does not create an untouched 2025 test after Notebook 03's 2025 results have been inspected.
- Publication timing of bank financial reports limits any claim of prediction being available at exact quarter end.

## Required final deliverables beyond the notebooks

- Multipage deployed Streamlit app and verified link.
- README with research objective, data source, setup, commands, expected outputs, model strengths/limitations, live URL and reproducibility steps.
- MIT or Apache-2.0 license.
- `pyproject.toml` **and actual native `uv.lock`** (or verified alternative full containerization).
- Data and report packaged per the university upload requirements. Verify exact file naming and submission page against the official brief.
- A clear report showing the dataset's purpose, literature, actual results, limitations, ethics, Harvard citations and project decisions; no fabricated performance claims or retroactive Git timestamps.
