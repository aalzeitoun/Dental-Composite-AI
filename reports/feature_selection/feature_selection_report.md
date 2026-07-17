# Feature Selection and Ablation Report

## Validation design

- Original target observations: **21**
- Validation: **leave-one-composite-out**
- Imputation and scaling: fitted **inside each fold**
- Augmentation: **none**
- Selection interpretation: exploratory because the dataset is very small

## Feature sets

- `filler_amount_only`: 5 features
- `composition_minimal`: 15 features
- `composition_all`: 42 features
- `property_assisted`: 46 features
- `composition_without_filler_amount`: 37 features
- `composition_without_morphology`: 32 features
- `composition_without_monomer`: 30 features
- `composition_without_filler_chemistry`: 27 features

## Best observed configuration

- Feature set: `composition_without_morphology`
- Model: `bayesian_ridge`
- RMSE: **25.636 MPa**
- MAE: **21.708 MPa**
- R²: **-0.137**
- RMSE change versus dummy: **-0.389 MPa**

## Interpretation

No non-dummy configuration beats the mean baseline on RMSE. Feature rankings should therefore not be presented as validated scientific importance.

## Ranked configurations

| feature_set                          | model          |   n_features |    rmse |    mae |      r2 |   rmse_improvement_vs_dummy | beats_dummy_rmse   |
|:-------------------------------------|:---------------|-------------:|--------:|-------:|--------:|----------------------------:|:-------------------|
| composition_without_morphology       | bayesian_ridge |           32 |  25.636 | 21.708 |  -0.137 |                      -0.389 | False              |
| filler_amount_only                   | ridge_alpha_10 |            5 |  26.143 | 22.009 |  -0.182 |                      -0.897 | False              |
| filler_amount_only                   | bayesian_ridge |            5 |  26.533 | 22.850 |  -0.218 |                      -1.287 | False              |
| composition_without_monomer          | bayesian_ridge |           30 |  27.334 | 22.378 |  -0.292 |                      -2.087 | False              |
| filler_amount_only                   | ridge_alpha_1  |            5 |  27.499 | 22.474 |  -0.308 |                      -2.252 | False              |
| composition_minimal                  | bayesian_ridge |           15 |  27.885 | 23.005 |  -0.345 |                      -2.638 | False              |
| composition_without_morphology       | ridge_alpha_10 |           32 |  30.487 | 24.172 |  -0.608 |                      -5.240 | False              |
| property_assisted                    | bayesian_ridge |           46 |  32.322 | 24.575 |  -0.807 |                      -7.076 | False              |
| composition_all                      | bayesian_ridge |           42 |  36.099 | 25.840 |  -1.254 |                     -10.852 | False              |
| composition_without_filler_amount    | bayesian_ridge |           37 |  36.289 | 25.399 |  -1.278 |                     -11.042 | False              |
| composition_without_morphology       | ridge_alpha_1  |           32 |  42.642 | 32.523 |  -2.145 |                     -17.396 | False              |
| composition_without_filler_chemistry | bayesian_ridge |           27 |  51.110 | 30.992 |  -3.518 |                     -25.864 | False              |
| composition_without_filler_chemistry | ridge_alpha_10 |           27 | 101.381 | 41.407 | -16.778 |                     -76.134 | False              |
| composition_minimal                  | ridge_alpha_10 |           15 | 102.652 | 43.120 | -17.227 |                     -77.406 | False              |
| composition_all                      | ridge_alpha_10 |           42 | 109.218 | 44.243 | -19.633 |                     -83.971 | False              |
| composition_without_monomer          | ridge_alpha_10 |           30 | 109.264 | 46.432 | -19.650 |                     -84.018 | False              |
| composition_without_filler_amount    | ridge_alpha_10 |           37 | 110.399 | 46.111 | -20.081 |                     -85.152 | False              |
| property_assisted                    | ridge_alpha_10 |           46 | 113.664 | 48.438 | -21.347 |                     -88.418 | False              |
| composition_minimal                  | ridge_alpha_1  |           15 | 152.197 | 56.228 | -39.067 |                    -126.951 | False              |
| composition_without_monomer          | ridge_alpha_1  |           30 | 156.279 | 61.640 | -41.245 |                    -131.032 | False              |
