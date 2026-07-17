from pathlib import Path

import pandas as pd
import pytest

from dental_ai.model_benchmark import benchmark_models, evaluate_model_zoo, run_benchmark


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


def test_model_zoo_contains_baseline_and_small_data_models():
    models = benchmark_models()
    assert "dummy_mean" in models
    assert "bayesian_ridge" in models
    assert "gaussian_process_matern" in models
    assert "extra_trees" in models


def test_evaluate_model_zoo_returns_ranked_metrics_and_predictions():
    frame = _frame()
    metrics, predictions = evaluate_model_zoo(frame, ["filler_wt_pct", "filler_vol_pct"])
    assert len(metrics) == len(benchmark_models())
    assert len(predictions) == len(frame) * len(benchmark_models())
    assert metrics["rank_rmse"].min() == 1
    assert metrics["rmse"].notna().all()
    assert set(["rmse_improvement_vs_dummy", "beats_dummy_rmse"]).issubset(metrics.columns)


def test_evaluate_model_zoo_rejects_missing_features():
    with pytest.raises(ValueError, match="Missing requested feature"):
        evaluate_model_zoo(_frame(), ["not_a_feature"])


def test_run_benchmark_writes_expected_artifacts(tmp_path: Path):
    frame = _frame()
    input_path = tmp_path / "normalized.csv"
    output_dir = tmp_path / "benchmark"
    frame.to_csv(input_path, index=False)

    summary = run_benchmark(input_path, output_dir, feature_set="filler_amount_only")

    assert summary["models_evaluated"] == len(benchmark_models())
    assert (output_dir / "model_rankings.csv").exists()
    assert (output_dir / "oof_predictions.csv").exists()
    assert (output_dir / "model_benchmark_report.md").exists()
    assert (output_dir / "model_benchmark_summary.json").exists()
