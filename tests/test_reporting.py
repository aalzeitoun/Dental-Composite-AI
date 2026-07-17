import json
from pathlib import Path

from dental_ai.reporting import build_project_summary, collect_summaries, generate_final_report


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _reports(root: Path) -> None:
    _write(root / "data_validation/dataset_validation.json", {"rows": 24, "target_available": 21, "missing_targets": 3, "status": "PASS WITH WARNINGS"})
    _write(root / "eda/dataset_health.json", {"rows": 24})
    _write(root / "feature_selection/feature_selection_summary.json", {"n_non_dummy_configurations_beating_baseline": 0})
    _write(root / "model_benchmark/model_benchmark_summary.json", {"best_model": "gaussian_process_matern", "best_rmse": 25.348, "best_mae": 21.398, "best_r2": -0.111, "rmse_improvement_vs_dummy": -0.101, "beats_dummy_rmse": False})
    _write(root / "uncertainty/uncertainty_summary.json", {"intervals": [{"method": "residual", "nominal_level": 0.95, "empirical_coverage": 0.952, "mean_interval_width": 98.6}]})
    _write(root / "interpretability/interpretability_summary.json", {"interpretation_status": "exploratory_only", "top_feature": "filler_pct_warning"})


def test_collect_and_build_summary(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _reports(reports)
    summaries = collect_summaries(reports)
    project = build_project_summary(summaries)
    assert project["dataset_rows"] == 24
    assert project["beats_dummy_rmse"] is False
    assert project["interpretation_status"] == "exploratory_only"


def test_reuse_existing_generates_final_artifacts(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _reports(reports)
    output = reports / "final"
    result = generate_final_report(reports_root=reports, output_dir=output, reuse_existing=True)
    assert result["best_model"] == "gaussian_process_matern"
    for filename in ["scientific_report.md", "project_summary.json", "pipeline_status.json", "software_versions.json", "reproducibility.json"]:
        assert (output / filename).exists()
    text = (output / "scientific_report.md").read_text(encoding="utf-8")
    assert "No evaluated model outperformed" in text
    assert "exploratory" in text.lower()


def test_missing_stage_report_raises(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _reports(reports)
    (reports / "eda/dataset_health.json").unlink()
    try:
        collect_summaries(reports)
    except FileNotFoundError as exc:
        assert "dataset_health.json" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError")
