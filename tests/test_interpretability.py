from pathlib import Path

import pandas as pd
import pytest

from dental_ai.interpretability import cross_validated_permutation_importance, run_interpretability


def synthetic_frame(n=15):
    return pd.DataFrame(
        {
            "record_id": [f"T{i:03d}" for i in range(n)],
            "flexural_strength_mean_mpa": [80 + 3 * i for i in range(n)],
            "filler_wt_pct": [50 + i for i in range(n)],
            "filler_vol_pct": [40 + i / 2 for i in range(n)],
            "missing_filler_wt": [0] * n,
            "missing_filler_vol": [0] * n,
            "filler_pct_warning": [0] * n,
            "morph_has_nano": [i % 2 for i in range(n)],
            "monomer_known": [1] * n,
            "filler_known": [1] * n,
        }
    )


def test_cross_validated_permutation_importance_returns_all_features():
    df = synthetic_frame()
    columns = ["filler_wt_pct", "filler_vol_pct"]
    result, meta = cross_validated_permutation_importance(
        df, columns, model_name="ridge_alpha_10", repeats=2, random_state=7
    )
    assert set(result["feature"]) == set(columns)
    assert result["rmse_increase"].notna().all()
    assert meta["n_samples"] == len(df)


def test_permutation_repeats_must_be_positive():
    with pytest.raises(ValueError):
        cross_validated_permutation_importance(
            synthetic_frame(), ["filler_wt_pct"], model_name="ridge_alpha_10", repeats=0
        )


def test_run_interpretability_writes_reports(tmp_path: Path):
    input_path = tmp_path / "data.csv"
    output_dir = tmp_path / "reports"
    synthetic_frame().to_csv(input_path, index=False)
    summary = run_interpretability(
        input_path,
        output_dir,
        feature_set="composition_all",
        model_name="ridge_alpha_10",
        repeats=2,
        random_state=3,
    )
    assert (output_dir / "permutation_importance.csv").exists()
    assert (output_dir / "interpretability_report.md").exists()
    assert (output_dir / "interpretability_summary.json").exists()
    assert summary["interpretation_status"] in {"supported", "exploratory_only"}


def test_unknown_model_is_rejected(tmp_path: Path):
    input_path = tmp_path / "data.csv"
    synthetic_frame().to_csv(input_path, index=False)
    with pytest.raises(ValueError):
        run_interpretability(input_path, tmp_path / "out", model_name="not_a_model", repeats=1)
