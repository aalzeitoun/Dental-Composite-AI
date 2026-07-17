from pathlib import Path

import pandas as pd

from dental_ai.eda import generate_eda, numeric_summary, target_correlations
from dental_ai.schema import (
    ELASTIC_MODULUS_MEAN,
    FILLER_WT_PCT,
    FLEXURAL_STRENGTH_MEAN,
    HARDNESS_MEAN,
    RECORD_ID,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame({
        RECORD_ID: ["DC0001", "DC0002", "DC0003", "DC0004"],
        FLEXURAL_STRENGTH_MEAN: [80.0, 100.0, 120.0, None],
        FILLER_WT_PCT: [60.0, 70.0, 80.0, 75.0],
        HARDNESS_MEAN: [40.0, 50.0, 60.0, 55.0],
        ELASTIC_MODULUS_MEAN: [7.0, 9.0, 11.0, None],
        "Manufacturer": ["A", "A", "B", "B"],
        "Composite": ["C1", "C2", "C3", "C4"],
        "Type": ["Flowable", "Hybrid", "Hybrid", None],
    })


def test_numeric_summary_contains_availability() -> None:
    result = numeric_summary(sample_frame())
    target = result[result["feature"] == FLEXURAL_STRENGTH_MEAN].iloc[0]
    assert int(target["available"]) == 3
    assert int(target["missing"]) == 1


def test_target_correlations_are_pairwise() -> None:
    result = target_correlations(sample_frame())
    filler = result[result["feature"] == FILLER_WT_PCT].iloc[0]
    assert int(filler["n"]) == 3
    assert filler["spearman"] == 1.0


def test_generate_eda_writes_reports(tmp_path: Path) -> None:
    input_csv = tmp_path / "normalized.csv"
    output_dir = tmp_path / "eda"
    sample_frame().to_csv(input_csv, index=False)
    summary = generate_eda(input_csv, output_dir)
    assert summary["rows"] == 4
    assert (output_dir / "dataset_summary.md").exists()
    assert (output_dir / "dataset_health.json").exists()
    assert (output_dir / "feature_statistics.csv").exists()
    assert (output_dir / "figures" / "target_distribution.png").exists()
