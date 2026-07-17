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

## Step 2: deterministic descriptor parsing and ablation

This step adds `src/dental_ai/text_descriptors.py`, an auditable descriptor layer for the small-data regime. It avoids high-dimensional tokenization and instead extracts a small number of deterministic flags:

- monomer family indicators such as Bis-GMA, Bis-EMA, UDMA, TEGDMA, EBPDMA/EBPADMA, PMMA, epoxy/silorane, and methacrylate/silane text;
- filler chemistry indicators such as silica/SiO2, zirconia/Zr, barium/Ba, aluminum/alumina/Al, boron/B, fluoride/F, ytterbium/Yb, quartz, glass/ceramic, fiber, titanium/TiO2, and zinc/ZnO;
- morphology indicators such as nano, micro, hybrid, cluster, prepolymer, flowable, and bulk-fill;
- approximate particle-size min/max in nm when explicitly present in the filler text.

The evaluation now runs feature-set ablations under the same leakage-free leave-one-out protocol:

1. `filler_numeric_only`
2. `composition_minimal`
3. `composition_text_descriptors`
4. `property_assisted`

Generated outputs are in `reports/descriptor_ablation/`, including:

- `modeling_table.csv`
- `descriptor_audit.csv`
- `metrics_summary.csv`
- out-of-fold predictions for each feature set

Current result: the richer text descriptors still do **not** produce a robust model that clearly beats the dummy baseline. The best run is `property_assisted + gpr_fixed_kernel`, with RMSE about `25.14` and R² about `-0.09`, only marginally different from the dummy mean baseline RMSE of about `25.25`. This reinforces the current conclusion: the project should be presented as small-data materials informatics, not as a high-accuracy predictor yet.

## Step 3: reproducible environment

This step adds a repo-ready Python package configuration and Docker environment.

### Local development

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

Run the validation pipeline:

```bash
dental-evaluate --input data/raw/original_dataset.csv --out reports/leak_free_validation
```

Equivalent module command:

```bash
python -m dental_ai.evaluate --input data/raw/original_dataset.csv --out reports/leak_free_validation
```

### Docker

```bash
docker build -t dental-composite-ai .
docker run --rm dental-composite-ai
```

Run evaluation inside Docker:

```bash
docker run --rm dental-composite-ai dental-evaluate --input data/raw/original_dataset.csv --out reports/leak_free_validation
```

### Git commands for this step

```bash
git checkout refactor/small-data-materials-ai

git add Dockerfile .dockerignore Makefile pyproject.toml README_refactor.md reports/.gitkeep

git commit -m "Add reproducible package and Docker environment"

git push
```

## Step 4: Scientific data normalization and validation

The project now includes a scientific data layer that normalizes raw literature-extracted values into explicit measurement columns and produces validation reports.

Run locally:

```bash
python -m dental_ai.validate
# or, after installing the package
# dental-validate
```

Run with Docker:

```bash
docker build -t dental-composite-ai .
docker run --rm dental-composite-ai dental-validate
```

Generated outputs:

- `data/processed/normalized_dataset.csv`
- `reports/data_validation/dataset_validation.md`
- `reports/data_validation/dataset_validation.json`

The validator intentionally reports missing targets and ambiguous filler-percentage parses as warnings instead of silently dropping or coercing rows.


## Step 5: Reproducible exploratory data analysis

Generate EDA from the validated normalized dataset:

```bash
dental-eda
```

With Docker:

```bash
docker run --rm dental-composite-ai dental-eda
```

Outputs are written to `reports/eda/`, including dataset health metadata, feature statistics, target correlations, missingness summaries, and reproducible figures. Correlation results are descriptive only because the dataset is small and incomplete.


## Step 6: Feature selection and ablation

Run a leakage-free comparison of domain-defined feature groups:

```bash
dental-feature-select
# or
docker run --rm dental-composite-ai dental-feature-select
```

Outputs are written to `reports/feature_selection/`. The report compares cumulative
composition sets and leave-one-group-out ablations against a mean baseline. Rankings
are exploratory because the dataset contains only 21 target observations.


## Step 7: leak-free model benchmark

Run a fixed, auditable benchmark of small-data regressors using the feature groups defined in Step 6:

```bash
dental-benchmark
```

Docker:

```bash
docker run --rm dental-composite-ai dental-benchmark
```

Artifacts are written to `reports/model_benchmark/`, including ranked metrics, leave-one-out predictions, the exact feature manifest, a JSON summary, and a Markdown scientific report. Hyperparameters are fixed before evaluation; the command does not tune and report on the same folds.


## Step 8: bootstrap uncertainty estimation

Estimate empirical prediction intervals while keeping each held-out composite outside preprocessing, model fitting, and bootstrap resampling:

```bash
dental-uncertainty
```

Docker:

```bash
docker run --rm dental-composite-ai dental-uncertainty
```

Artifacts are written to `reports/uncertainty/`, including out-of-fold intervals, empirical coverage, calibration figures, the exact feature manifest, and a scientific limitations report. These bootstrap intervals are exploratory and do not provide guaranteed future-sample coverage.


## Step 9: guarded model interpretability

Run:

```bash
dental-interpret
```

This generates cross-validated permutation importance and exploratory ICE/PDP-style effect curves under `reports/interpretability/`. Because the current best model does not outperform the dummy baseline, all interpretations are explicitly labeled exploratory rather than causal or predictive evidence.
