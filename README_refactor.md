# Dental Composite AI — Small-Data Validation Refactor

This refactor starts the rebuild with a leak-free validation backbone. It removes augmentation from the main evaluation path and evaluates small-data models against a dummy mean baseline using one original composite per validation fold.

## Why this refactor exists

The previous project narrative emphasized high accuracy from boosted-tree models and SHAP plots. The saved metrics showed negative cross-validated R², so the project should first establish whether any model beats a simple baseline under honest validation.

## Run

```bash
pip install pandas numpy scikit-learn pytest
PYTHONPATH=src python -m dental_ai.evaluate --input data/raw/original_dataset.csv --out reports/leak_free_validation
PYTHONPATH=src pytest -q
```

## What this version does

- Parses flexural strength, hardness, and modulus into mean/SD columns.
- Parses filler wt% and vol% conservatively.
- Adds low-dimensional deterministic chemistry/type flags.
- Uses no data augmentation.
- Fits imputation and scaling inside each validation fold.
- Compares DummyRegressor, Ridge, BayesianRidge, Huber, SVR, and fixed-kernel GaussianProcessRegressor.
- Saves out-of-fold predictions and metrics.

## Next steps

1. Review `reports/leak_free_validation/metrics_summary.csv`.
2. Decide which feature set is scientifically meaningful.
3. Improve parsers only after this baseline is stable.
4. Add visual diagnostics from out-of-fold predictions.
5. Rewrite the public project narrative as small-data materials informatics.
