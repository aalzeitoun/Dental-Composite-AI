# Small-Data Model Benchmark

## Evaluation protocol

- Feature set: `composition_without_morphology` (32 features)
- Target observations: **21**
- Validation: **leave-one-composite-out**
- Imputation and scaling: fitted **inside each fold**
- Hyperparameters: fixed before evaluation; no tuning on reported predictions
- Data augmentation: none

## Baseline

- Dummy mean RMSE: **25.247 MPa**
- Dummy mean MAE: **21.493 MPa**

## Best non-dummy configuration

- Model: `gaussian_process_matern`
- RMSE: **25.348 MPa**
- MAE: **21.398 MPa**
- R²: **-0.111**
- RMSE improvement versus dummy: **-0.101 MPa**

## Scientific interpretation

No candidate model beats the mean baseline on leave-one-out RMSE.
The current dataset does not support a claim of useful out-of-sample prediction.

## Ranked models

| Rank | Model | RMSE | MAE | R² | ΔRMSE vs dummy | Beats dummy |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | `dummy_mean` | 25.247 | 21.493 | -0.103 | +0.000 | no |
| 2 | `gaussian_process_matern` | 25.348 | 21.398 | -0.111 | -0.101 | no |
| 3 | `gaussian_process_rbf` | 25.397 | 21.469 | -0.116 | -0.150 | no |
| 4 | `bayesian_ridge` | 25.636 | 21.708 | -0.137 | -0.389 | no |
| 5 | `random_forest` | 25.875 | 22.715 | -0.158 | -0.628 | no |
| 6 | `ridge_alpha_100` | 26.085 | 22.667 | -0.177 | -0.839 | no |
| 7 | `svr_rbf` | 26.533 | 21.516 | -0.218 | -1.287 | no |
| 8 | `svr_linear` | 27.810 | 22.377 | -0.338 | -2.564 | no |
| 9 | `extra_trees` | 29.927 | 24.492 | -0.549 | -4.680 | no |
| 10 | `ridge_alpha_10` | 30.487 | 24.172 | -0.608 | -5.240 | no |
| 11 | `elastic_net` | 39.484 | 29.999 | -1.697 | -14.237 | no |
| 12 | `linear_regression` | 39.528 | 29.730 | -1.703 | -14.281 | no |
| 13 | `ridge_alpha_1` | 42.642 | 32.523 | -2.145 | -17.396 | no |

## Guardrail

Interpretability should only be promoted to a scientific conclusion after a model demonstrates stable improvement over the baseline under independent or nested validation.
