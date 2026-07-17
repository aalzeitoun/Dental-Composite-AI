# Dental Composite AI

A reproducible **small-data materials informatics** framework demonstrated on literature-derived dental-composite flexural strength data.

The project emphasizes scientific validity over optimistic model claims: deterministic parsing, explicit data validation, leak-free evaluation, baseline comparison, uncertainty calibration, and guarded interpretability.

## Current conclusion

The dataset contains 24 literature formulations and 21 usable flexural-strength targets. Under leave-one-out validation, no evaluated model outperforms a simple mean predictor. Uncertainty intervals are wide, and interpretability outputs are therefore marked as exploratory only.

This repository is best understood as a rigorous research pipeline and extensible software framework—not as a production-ready strength predictor.

## Pipeline

```text
Raw literature CSV
        ↓
Scientific parsing and validation
        ↓
Normalized dataset
        ↓
Exploratory data analysis
        ↓
Feature-group ablation
        ↓
Leak-free model benchmark
        ↓
Prediction uncertainty
        ↓
Guarded interpretability
        ↓
Final scientific report
```

## Quick start with Docker

Build and run all tests:

```bash
docker build --no-cache -t dental-composite-ai .
docker run --rm dental-composite-ai
```

Run the complete pipeline and regenerate every report:

```bash
docker run --rm dental-composite-ai dental-report
```

Assembling the final report from existing Step 4–9 outputs is faster:

```bash
docker run --rm dental-composite-ai dental-report --reuse-existing
```

## Local installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

## Commands

| Command | Purpose |
|---|---|
| `dental-validate` | Parse, normalize, and validate the raw dataset |
| `dental-eda` | Generate dataset summaries and figures |
| `dental-feature-select` | Compare feature groups and ablations |
| `dental-benchmark` | Benchmark small-data regression models leak-free |
| `dental-uncertainty` | Estimate and calibrate prediction intervals |
| `dental-interpret` | Generate guarded permutation importance and effect curves |
| `dental-report` | Run the full workflow and create the final report |

Equivalent Make targets include `make test`, `make report`, and `make report-fast`.

## Final outputs

`dental-report` creates:

```text
reports/final/
├── scientific_report.md
├── project_summary.json
├── pipeline_status.json
├── reproducibility.json
└── software_versions.json
```

Earlier stage artifacts remain under their corresponding directories in `reports/`.

## Scientific safeguards

- Leave-one-out validation is used because the measured dataset is very small.
- Imputation, scaling, encoding, and model fitting happen inside each training fold.
- Synthetic augmentation is not used during evaluation.
- Every model is compared against a `DummyRegressor` mean baseline.
- Uncertainty coverage and interval width are both reported.
- Interpretability is labeled `exploratory_only` unless the selected model beats the baseline.
- Correlations and feature rankings are associations, not causal evidence.

## Repository structure

```text
data/raw/                 Original literature table
data/processed/           Normalized scientific dataset
src/dental_ai/            Reusable pipeline modules
tests/                    Automated tests
reports/                  Generated scientific outputs
```

## Recommended next research step

Expand and independently curate the dataset. Useful additions include standardized test conditions, specimen geometry, curing protocol, aging conditions, resin chemistry, filler surface treatment, and measurement uncertainty. Model performance and interpretation should then be re-evaluated on an external holdout dataset.

## Scope

Although dental composites are the reference use case, the architecture is intended to be adapted to other small-data materials domains such as ceramics, polymers, cements, alloys, and biomaterials.
