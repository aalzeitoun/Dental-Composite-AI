from pathlib import Path

import pandas as pd

from dental_ai.feature_selection import (
    TARGET,
    evaluate_feature_set,
    experiment_feature_sets,
    feature_groups,
    run,
)


def test_feature_groups_are_nonempty_and_distinct():
    groups = feature_groups()
    assert set(groups) == {
        "filler_amount",
        "morphology",
        "monomer",
        "filler_chemistry",
        "measured_properties",
    }
    assert all(groups.values())


def test_experiment_sets_use_available_columns_only():
    df = pd.DataFrame(
        {
            "filler_wt_pct": [70.0],
            "missing_filler_wt": [0],
            "morph_has_nano": [1],
        }
    )
    sets = experiment_feature_sets(df)
    assert "filler_amount_only" in sets
    assert all(column in df.columns for columns in sets.values() for column in columns)


def test_evaluation_produces_oof_metrics():
    df = pd.DataFrame(
        {
            "record_id": [f"DC{i:04d}" for i in range(1, 7)],
            TARGET: [80, 90, 100, 110, 120, 130],
            "filler_wt_pct": [60, 65, 70, 75, 80, 85],
            "missing_filler_wt": [0, 0, 0, 0, 0, 0],
        }
    )
    metrics, predictions = evaluate_feature_set(
        df, ["filler_wt_pct", "missing_filler_wt"]
    )
    assert {"model", "rmse", "mae", "r2"}.issubset(metrics.columns)
    assert len(predictions) == len(df) * len(metrics)


def test_run_generates_reports(tmp_path: Path):
    source = Path("data/processed/normalized_dataset.csv")
    output = tmp_path / "feature_selection"
    payload = run(source, output)
    assert payload["n_target_rows"] > 0
    assert (output / "feature_selection_report.md").exists()
    assert (output / "ranked_configurations.csv").exists()
    assert (output / "feature_selection_summary.json").exists()
