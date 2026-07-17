# Scientific Pipeline Report

## Executive summary

The dataset contains **24** literature formulations, with **21** usable flexural-strength targets and **3** missing targets.

The best evaluated non-dummy model was **gaussian_process_matern**, with leave-one-out RMSE of **25.348 MPa**, MAE of **21.398 MPa**, and R² of **-0.111**.

**Main conclusion:** No evaluated model outperformed the mean baseline under leave-one-out validation.

## Reproducible workflow

```text
Literature CSV
      ↓
Scientific validation and normalization
      ↓
Exploratory data analysis
      ↓
Feature-group ablation
      ↓
Leak-free model benchmark
      ↓
Uncertainty calibration
      ↓
Guarded interpretability
      ↓
Final scientific report
```

## Dataset quality

- Validation status: **PASS WITH WARNINGS**
- Rows: **24**
- Measured targets: **21**
- Missing targets: **3**

## Predictive evaluation

- Best model: **gaussian_process_matern**
- RMSE: **25.348 MPa**
- MAE: **21.398 MPa**
- R²: **-0.111**
- RMSE improvement versus dummy: **-0.101 MPa**
- Beats dummy baseline: **no**

A negative or near-zero R² and failure to beat the dummy baseline mean that the current data do not support a reliable predictive claim.

## Uncertainty

- Bootstrap 95% coverage: **19.0%**, mean width **20.4 MPa**
- Nested-residual 95% coverage: **95.2%**, mean width **98.6 MPa**

Coverage near the nominal level is desirable, but very wide intervals indicate low practical precision.

## Interpretability guardrail

- Status: **exploratory_only**
- Top ranked feature: **filler_pct_warning**

Because the selected model does not outperform the baseline, feature rankings and effect curves are hypothesis-generating only. They must not be interpreted as causal materials-science findings.

## Pipeline status

| Stage | Status |
|---|---|
| Validation | reused |
| Eda | reused |
| Feature Selection | reused |
| Model Benchmark | reused |
| Uncertainty | reused |
| Interpretability | reused |

## Recommended next action

Expand and independently curate the literature dataset before claiming predictive utility.

## Reproducibility note

All model comparisons use leave-one-out evaluation, with preprocessing fitted inside each training fold. No synthetic augmentation is used in evaluation. The reports are descriptive for this small literature dataset and should be re-evaluated after independent data expansion.
