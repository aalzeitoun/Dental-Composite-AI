# Exploratory Data Analysis

- Rows: **24**
- Columns: **63**
- Targets available: **21**
- Missing targets: **3**
- Duplicate composite records: **0**
- Mean cell missingness: **7.5%**

## Interpretation

This report is descriptive, not evidence of causal relationships. Correlations are based on very small and incomplete paired samples and must be interpreted cautiously.

## Numeric signal screening

| feature                  |   n |   pearson |   spearman |
|:-------------------------|----:|----------:|-----------:|
| filler_wt_pct            |  16 |     0.454 |      0.393 |
| filler_vol_pct           |  16 |     0.363 |      0.331 |
| hardness_mean_n_per_mm2  |  18 |     0.123 |      0.288 |
| elastic_modulus_mean_gpa |  14 |     0.164 |      0.007 |

## Recommendation

Increase independent observations before relying on high-capacity models.
