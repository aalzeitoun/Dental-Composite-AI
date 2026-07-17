# Bootstrap Uncertainty Report

## Protocol

- Model: `gaussian_process_matern`
- Feature set: `composition_without_morphology` (32 features)
- Target observations: **21**
- Outer validation: **leave-one-composite-out**
- Bootstrap resamples per outer fold: **100**
- Preprocessing is refitted within every bootstrap sample
- The held-out observation is excluded from all fitting and resampling

## Point-prediction performance

- RMSE: **25.348 MPa**
- MAE: **21.398 MPa**
- R²: **-0.111**
- Mean bootstrap prediction SD: **5.352 MPa**
- Spearman correlation between estimated uncertainty and absolute error: **-0.230**

## Interval calibration

| Method | Nominal | Empirical coverage | Coverage gap | Mean width (MPa) | Median width (MPa) |
|---|---:|---:|---:|---:|---:|
| `bootstrap` | 80% | 14.3% | -65.7% | 13.341 | 13.239 |
| `bootstrap` | 95% | 19.0% | -76.0% | 20.434 | 20.397 |
| `residual` | 80% | 85.7% | +5.7% | 72.132 | 71.674 |
| `residual` | 95% | 95.2% | +0.2% | 98.565 | 99.984 |

## Scientific interpretation

Bootstrap intervals quantify sensitivity to resampling the available training composites; nested residual intervals use inner leave-one-out errors to expose observed model error. Neither method guarantees future-sample coverage or compensates for literature bias, measurement heterogeneity, missing descriptors, or domain shift.

With only 21 target observations, empirical coverage is itself highly uncertain. Use these outputs to expose uncertainty—not to claim clinical or materials-design reliability.
