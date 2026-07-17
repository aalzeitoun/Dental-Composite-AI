# Model Interpretability Report

## Guardrail

The selected model **does not beat** the leave-one-out mean baseline.
Therefore all feature importance and effect plots in this report are **exploratory model diagnostics**, not scientific or causal conclusions.

## Configuration

- Model: `gaussian_process_matern`
- Feature set: `composition_without_morphology`
- Samples: **21**
- Features: **32**
- Model LOO RMSE: **25.348 MPa**
- Dummy LOO RMSE: **25.247 MPa**

## Cross-validated permutation importance

A feature is shuffled only in held-out folds. A positive RMSE increase means predictions became worse after shuffling that feature.

| Rank | Feature | RMSE increase (MPa) |
|---:|---|---:|
| 1 | `filler_pct_warning` | +0.177 |
| 2 | `monomer_has_pmma` | +0.008 |
| 3 | `monomer_has_methacrylate_silane` | +0.002 |
| 4 | `filler_has_titanium_tio2` | +0.001 |
| 5 | `filler_has_zinc_zno` | +0.001 |
| 6 | `filler_has_quartz` | +0.000 |
| 7 | `monomer_has_silorane_epoxy` | +0.000 |
| 8 | `filler_has_fiber` | -0.000 |
| 9 | `filler_has_glass` | -0.001 |
| 10 | `monomer_descriptor_count` | -0.001 |

## Effect curves

ICE curves show how the fitted model's prediction changes when one feature is varied while other recorded values are held fixed. The bold line is the average response. These curves are fitted on the full dataset and must not be interpreted as causal effects.

## SHAP status

SHAP is intentionally not a required dependency for this small project. The report prioritizes model-agnostic, cross-validated permutation importance. Optional SHAP analysis should only be promoted after a model demonstrates stable baseline improvement.
