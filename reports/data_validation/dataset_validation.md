# Dataset Validation Report

Generated UTC: `2026-07-09T10:51:43.716014+00:00`
Parser version: `0.1.0`

**Dataset status:** PASS WITH WARNINGS

## Summary

- Rows: 24
- Target available: 21
- Missing targets: 3
- Filler parse warnings: 1
- Errors: 0
- Warnings: 4

## Issues requiring review

| Severity | Code | Row | Column | Message |
|---|---|---|---|---|
| warning | missing_target | DC0002 | flexural_strength_mean_mpa | Flexural-strength target is missing; row will be excluded from supervised modeling. |
| warning | missing_target | DC0004 | flexural_strength_mean_mpa | Flexural-strength target is missing; row will be excluded from supervised modeling. |
| warning | missing_target | DC0005 | flexural_strength_mean_mpa | Flexural-strength target is missing; row will be excluded from supervised modeling. |
| warning | filler_parse_warning | DC0023 | Filler percentage | Filler percentage needs manual review: wt+multiple_wt_ambiguous. |
