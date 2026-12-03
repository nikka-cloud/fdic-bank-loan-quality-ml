# LoanQuality Lab — release audit and exact deployment steps

**Scope:** This patch does not change the four research notebooks, the frozen model, or the recorded scores. It supplies the nine already-generated public FDIC data/evaluation assets missing from your local `app_data/`, fixes deprecated Streamlit `use_container_width` calls on three pages, and makes the file-based release check fail clearly instead of crashing.

## Why the release checker failed

Your terminal showed all nine public data files as `FAIL`, then `FileNotFoundError` for `app_data/fdic_test_predictions.csv`. The separate `scripts/prepare_app_assets.py` copied only the two model files. The smaller UX patch did not contain the public data assets from the earlier complete package.

## Install from Mac project root

1. Back up any local customizations and inspect `git status --short`.
2. Extract `LoanQuality_Lab_Release_Readiness_Patch.zip` into the root of your repository, preserving folders. It contains nine real data/evaluation files; the three page files use the latest synchronized revision with one deprecated argument replaced. No joblib model is bundled.
3. Run:

```bash
python scripts/prepare_app_assets.py
python scripts/verify_app_imports.py
python -m pytest -q tests/test_ml_core.py
python scripts/verify_project.py
python scripts/check_app_release.py
```

4. Confirm `RELEASE CHECK: PASS`. This only proves file completeness, manifest/metadata checks, saved 2025 MAE consistency and the expected scikit-learn version. It is not a public deployment or model-loading test.
5. Restart Streamlit: `python -m streamlit run app.py`. Test navigation, Data Explorer reset and filters, feature calculation, interactive training, Evaluation, and Forecast Simulator. Confirm Random Forest outputs are shown without a loading error.
6. Review staged changes with `git diff --cached --stat`, `git diff --cached --check`, and `git status --short`. Ensure `app_data/fdic_best_ml_pipeline.joblib` and `app_data/fdic_model_metadata.json` are included, but do not commit the whole `models/`, `results/` and `data/` directories blindly. Review the GitHub repository's data-sharing policies before committing.
7. Commit and push verified app/source/assets; verify the new commit on GitHub. Do **not** manufacture weekly commits.
8. Generate a native dependency lock from the project's existing compatible `pyproject.toml`: `uv lock`. Check it succeeds; only then commit `uv.lock`. An installed environment does not itself demonstrate a native lock. If you run `uv sync`, rerun tests, because the interpreter environment may change.
9. Deploy from [Streamlit Community Cloud](https://share.streamlit.io/): authorize the existing GitHub repository; choose branch `main`, entrypoint `app.py`, and Python **3.11** in Advanced settings. Check the deployment's app logs; open the real URL from another browser/incognito session and verify all pages and actual model inference. If the repo is private, ensure the examiner can access the *app*.
10. Put the exact verified public URL in `README.md` and the report. Final submission needs the Word/PDF report as required by your instructor, notebooks and the dataset ZIP with the correct university filename and student-ID conventions.

## Academic release claims we can and cannot make

- **Supported:** Public FDIC bank-quarter data; four notebooks; train/validation/test temporal separation; Ridge, Random Forest and Histogram Gradient Boosting; 2024 validation hyperparameter search; held-out 2025 scores; persistence MAE 0.257489 pp and Random Forest MAE 0.271579 pp; implemented local multipage Streamlit dashboard.
- **Not yet established by screenshots/log:** passed final asset audit on Mac, native `uv.lock`, public Streamlit URL, fresh environment install, or successful intranet submission.
- **Limitations:** 2025 final test has already been examined; no further tuning should claim untouched 2025 results. Forecast is illustrative (not live FDIC data), and severe deterioration is not reliably flagged. Quarterly reporting availability is later than quarter end.

## Marking criteria and learning outcomes

| Area | Current state |
| --- | --- |
| Practical A–E, 45 available marks | Strong implementation evidence in Notebooks 01–04, provided reproducible outputs are submitted |
| F Deployment, 10 | Working local multipage app shown; real public URL and release completeness still needed |
| G Version control, 5 | Real meaningful commits exist; weekly frequency cannot be retroactively created; finish README |
| H Reproducibility, 5 | `requirements.txt` present; no confirmed native lockfile or clean-install verification |
| LO1 | Clear business case; further support via cited banking literature/source licensing in report |
| LO2 | Three methods and hyperparameter comparisons; report must explain design assumptions and biases |
| LO3 | Working preprocessing, models and interface; verify final deployment/reproducibility for high band |
| LO4 | Strong, honest interpretation of persistence and failure on rare large changes |
| LO5 | MAE primary, with complementary RMSE/R² and subgroup/temporal analyses; justify choices |

**Grade warning:** Presence of a component does not guarantee its marks, and no numerical score can be promised before reviewing the completed report, link, lockfile and submission package.
