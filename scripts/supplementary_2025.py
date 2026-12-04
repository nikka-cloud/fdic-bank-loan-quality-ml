"""Fixed-configuration supplementary evaluation; run from the repository root.
Preserves the original 2025 predictions, model selection and release artifacts.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt

ROOT = next((x for x in (Path.cwd(), *Path.cwd().parents) if (x / "ml_core.py").is_file() and (x / "app_data").is_dir()), None)
if ROOT is None:
    raise FileNotFoundError("Start from the project root or its notebooks directory.")
sys.path.insert(0, str(ROOT))
from ml_core import make_pipeline, scores, CORE_FEATURES, TARGET

assert sklearn.__version__ == '1.9.1', f'Expected original sklearn 1.9.1; got {sklearn.__version__}'
DATA = ROOT / 'app_data'
OUT = ROOT / 'results' / 'supplementary_2025'
parts = {k: pd.read_parquet(DATA / f'fdic_{k}_features.parquet') for k in ('train', 'validation', 'test')}
assert [len(parts[k]) for k in parts] == [73275, 18390, 17888]
keys = ['CERT', 'REPDTE']
for k, df in parts.items():
    df['REPDTE'] = pd.to_datetime(df['REPDTE'], errors='raise')
    q = df['REPDTE'].dt.to_period('Q') + 1
    assert df['target_quarter'].astype(str).eq(q.astype(str)).all()
    assert not df.duplicated(keys).any()
    assert df[TARGET].between(0, 100).all()
    assert (q.dt.year.le(2023) if k == 'train' else q.dt.year.eq(2024 if k == 'validation' else 2025)).all()
all_keys = pd.concat([df[keys] for df in parts.values()], ignore_index=True)
assert not all_keys.duplicated(keys).any()
train, val, test = (parts[k] for k in ('train', 'validation', 'test'))
dev = pd.concat([train, val], ignore_index=True)
assert len(dev) == 91665

# Select one winner per trained family using the saved 2024 search ONLY.
search = pd.read_csv(DATA / 'fdic_validation_search.csv')
assert len(search) == 23
families = ['Ridge', 'Random Forest', 'Histogram Gradient Boosting']
winners = {name: search.loc[search.algorithm.eq(name)].sort_values(['MAE', 'RMSE', 'feature_group']).iloc[0] for name in families}
expected = {'Ridge': {'alpha': .1}, 'Random Forest': {'n_estimators': 100, 'max_depth': 10, 'min_samples_leaf': 10}, 'Histogram Gradient Boosting': {'learning_rate': .1, 'max_iter': 150, 'max_leaf_nodes': 15}}
for name, row in winners.items():
    assert row['feature_group'] == 'core'
    assert json.loads(row['parameters']) == expected[name], (name, row['parameters'])
print('Frozen 2024 configurations:')
for name in families:
    print(name, expected[name])

# Reuse original frozen predictions, rather than re-train the deployed Forest.
original = pd.read_csv(DATA / 'fdic_test_predictions.csv')
original['REPDTE'] = pd.to_datetime(original['REPDTE'], errors='raise')
cols = keys + [TARGET, 'NCLNLSR', 'prediction_persistence', 'prediction_best_ml']
p = test[keys + ['target_quarter', TARGET, 'NCLNLSR']].merge(original[cols], on=keys, how='left', validate='one_to_one', suffixes=('', '_saved'), sort=False)
assert len(p) == len(original) == len(test)
np.testing.assert_allclose(p[TARGET], p[TARGET + '_saved'], rtol=0, atol=1e-10)
np.testing.assert_allclose(p['NCLNLSR'], p['NCLNLSR_saved'], rtol=0, atol=1e-10)
np.testing.assert_allclose(p['NCLNLSR'], p['prediction_persistence'], rtol=0, atol=1e-10)
p = p.drop(columns=[TARGET + '_saved', 'NCLNLSR_saved'])
p = p.rename(columns={'prediction_best_ml': 'prediction_forest'})

# Train only the missing two models, with historical development data and unchanged settings.
# Merge on keys so predictions remain aligned even if saved CSV row order differs.
for name, col in [('Ridge', 'prediction_ridge'), ('Histogram Gradient Boosting', 'prediction_boosting')]:
    model = make_pipeline(name, expected[name])
    model.fit(dev[CORE_FEATURES], dev[TARGET])
    pred = test[keys].copy()
    pred[col] = model.predict(test[CORE_FEATURES])
    p = p.merge(pred, on=keys, how='left', validate='one_to_one', sort=False)

methods = {'Persistence': 'prediction_persistence', 'Ridge': 'prediction_ridge', 'Random Forest': 'prediction_forest', 'Histogram Gradient Boosting': 'prediction_boosting'}
metrics = pd.DataFrame([{'method': name, **scores(p[TARGET], p[col]), 'evaluation_status': 'original frozen' if name in ('Persistence', 'Random Forest') else 'supplementary; fixed 2024 settings', 'below_0': int((p[col] < 0).sum()), 'above_100': int((p[col] > 100).sum())} for name, col in methods.items()])
frozen = pd.read_csv(DATA / 'fdic_final_test_metrics.csv')
for name, row in [('Persistence', 0), ('Random Forest', 1)]:
    np.testing.assert_allclose(metrics.loc[metrics.method.eq(name), ['MAE','RMSE','R2']].to_numpy(dtype=float).ravel(), frozen.loc[row, ['MAE','RMSE','R2']].to_numpy(dtype=float), rtol=0, atol=1e-9)
print('\nOriginal metric consistency: PASS')
print(metrics.to_string(index=False))

# Export to a separate directory: original model/metrics remain untouched.
OUT.mkdir(parents=True, exist_ok=True)
metrics.to_csv(OUT / 'all_models_test_metrics.csv', index=False)
p.to_csv(OUT / 'all_models_test_predictions.csv', index=False)
validation_summary = pd.DataFrame([search.loc[search.algorithm.eq('Persistence')].iloc[0], *winners.values()])
validation_summary.to_csv(OUT / 'selected_validation_configurations.csv', index=False)
quarterly = pd.DataFrame({'target_quarter': sorted(p.target_quarter.astype(str).unique())})
for name, col in methods.items():
    error = (p[TARGET] - p[col]).abs().groupby(p.target_quarter.astype(str)).mean()
    quarterly[name] = quarterly.target_quarter.map(error)
quarterly.to_csv(OUT / 'all_models_quarterly_mae.csv', index=False)

# Visual evidence. These are generated from data/metrics, not manually approximated.
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for ax, metric in zip(axes, ['MAE', 'RMSE']):
    labels = ['Persistence', 'Ridge', 'Random Forest', 'Hist. Boosting']
    bars = ax.barh(labels, metrics[metric])
    ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
    ax.set_xlim(0, metrics[metric].max() * 1.22)
    ax.invert_yaxis()
    ax.set_xlabel(f'{metric} (percentage points)')
fig.suptitle('2025 comparison: original and supplementary evaluations')
fig.savefig(OUT / 'all_models_test_comparison.png', dpi=300, bbox_inches='tight')
plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
for name in methods:
    ax.plot(quarterly.target_quarter, quarterly[name], marker='o', label=name)
ax.set(xlabel='Target quarter', ylabel='MAE (percentage points)', title='2025 quarterly error comparison')
ax.legend(fontsize=9)
fig.savefig(OUT / 'all_models_quarterly_mae.png', dpi=300, bbox_inches='tight')
plt.close(fig)

# Additional EDA evidence from the training period only.
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.hist(train[TARGET], bins=100, log=True)
ax.set(xlabel='Next-quarter noncurrent-loan ratio (%)', ylabel='Observations (log scale)', title='Training target distribution (all 73,275 observations)')
fig.savefig(OUT / 'training_target_histogram.png', dpi=300, bbox_inches='tight')
plt.close(fig)
sample = train.sample(n=4000, random_state=42)
fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
ax.scatter(sample['NCLNLSR'], sample[TARGET], s=8, alpha=.25)
ax.plot([0, 5], [0, 5], '--', label='Persistence diagonal')
ax.set(xlim=(0, 5), ylim=(0, 5), xlabel='Current ratio (%)', ylabel='Next-quarter ratio (%)', title='Training scatter (4,000 sampled; 0–5% zoom)')
ax.legend()
fig.savefig(OUT / 'training_persistence_scatter.png', dpi=300, bbox_inches='tight')
plt.close(fig)
print('\nSaved evidence:', OUT)
print('Original selection remains Persistence; no 2025 retuning or reselection.')
