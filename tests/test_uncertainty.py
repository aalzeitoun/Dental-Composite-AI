from pathlib import Path

import pandas as pd
import pytest

from dental_ai.uncertainty import bootstrap_loo_intervals, run_uncertainty


def _frame(n: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": [f"DC{i:04d}" for i in range(1, n + 1)],
            "flexural_strength_mean_mpa": [80.0 + 3.0 * i for i in range(n)],
            "filler_wt_pct": [55.0 + i for i in range(n)],
            "filler_vol_pct": [35.0 + 0.5 * i for i in range(n)],
            "missing_filler_wt": [0] * n,
            "missing_filler_vol": [0] * n,
            "filler_pct_warning": [0] * n,
        }
    )


def test_bootstrap_intervals_are_leak_free_and_well_formed():
    predictions, metrics = bootstrap_loo_intervals(
        _frame(),
        ["filler_wt_pct", "filler_vol_pct"],
        model_name="bayesian_ridge",
        n_bootstrap=20,
        levels=[0.8, 0.95],
        random_state=7,
    )
    assert len(predictions) == 8
    assert set(["bootstrap_lower_80", "bootstrap_upper_80", "residual_lower_95", "residual_upper_95"]).issubset(predictions.columns)
    assert (predictions["residual_lower_95"] <= predictions["residual_upper_95"]).all()
    assert set(metrics["method"]) == {"bootstrap", "residual"}
    assert metrics["empirical_coverage"].between(0, 1).all()


def test_uncertainty_rejects_too_few_bootstraps():
    with pytest.raises(ValueError, match="At least 20"):
        bootstrap_loo_intervals(
            _frame(), ["filler_wt_pct"], model_name="bayesian_ridge", n_bootstrap=10
        )


def test_uncertainty_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown uncertainty model"):
        bootstrap_loo_intervals(_frame(), ["filler_wt_pct"], model_name="not_a_model", n_bootstrap=20)


def test_run_uncertainty_writes_artifacts(tmp_path: Path):
    input_path = tmp_path / "normalized.csv"
    output_dir = tmp_path / "uncertainty"
    _frame().to_csv(input_path, index=False)
    summary = run_uncertainty(
        input_path,
        output_dir,
        feature_set="filler_amount_only",
        model_name="bayesian_ridge",
        n_bootstrap=20,
        random_state=9,
    )
    assert summary["n_samples"] == 8
    assert (output_dir / "bootstrap_oof_predictions.csv").exists()
    assert (output_dir / "interval_calibration.csv").exists()
    assert (output_dir / "uncertainty_report.md").exists()
    assert (output_dir / "uncertainty_summary.json").exists()
    assert (output_dir / "prediction_intervals.png").exists()
    assert (output_dir / "interval_calibration.png").exists()
