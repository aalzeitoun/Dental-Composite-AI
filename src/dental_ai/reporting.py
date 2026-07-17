from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import sklearn

from .eda import generate_eda
from .feature_selection import run as run_feature_selection
from .interpretability import run_interpretability
from .model_benchmark import run_benchmark
from .scientific_data import build_scientific_dataset
from .uncertainty import run_uncertainty

STAGES = (
    "validation",
    "eda",
    "feature_selection",
    "model_benchmark",
    "uncertainty",
    "interpretability",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required report is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def collect_summaries(reports_root: Path) -> dict[str, dict[str, Any]]:
    paths = {
        "validation": reports_root / "data_validation" / "dataset_validation.json",
        "eda": reports_root / "eda" / "dataset_health.json",
        "feature_selection": reports_root / "feature_selection" / "feature_selection_summary.json",
        "model_benchmark": reports_root / "model_benchmark" / "model_benchmark_summary.json",
        "uncertainty": reports_root / "uncertainty" / "uncertainty_summary.json",
        "interpretability": reports_root / "interpretability" / "interpretability_summary.json",
    }
    return {name: _read_json(path) for name, path in paths.items()}


def _interval(summary: dict[str, Any], method: str, level: float) -> dict[str, Any] | None:
    for item in summary.get("intervals", []):
        if item.get("method") == method and abs(float(item.get("nominal_level", 0)) - level) < 1e-9:
            return item
    return None


def build_project_summary(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    validation = summaries["validation"]
    benchmark = summaries["model_benchmark"]
    uncertainty = summaries["uncertainty"]
    interpretation = summaries["interpretability"]
    residual95 = _interval(uncertainty, "residual", 0.95)

    beats_dummy = bool(benchmark.get("beats_dummy_rmse", False))
    conclusion = (
        "At least one evaluated model outperformed the mean baseline under leave-one-out validation."
        if beats_dummy
        else "No evaluated model outperformed the mean baseline under leave-one-out validation."
    )
    return {
        "dataset_rows": int(validation.get("rows", 0)),
        "target_available": int(validation.get("target_available", 0)),
        "missing_targets": int(validation.get("missing_targets", 0)),
        "validation_status": validation.get("status"),
        "best_model": benchmark.get("best_model"),
        "best_rmse_mpa": benchmark.get("best_rmse"),
        "best_mae_mpa": benchmark.get("best_mae"),
        "best_r2": benchmark.get("best_r2"),
        "beats_dummy_rmse": beats_dummy,
        "rmse_improvement_vs_dummy_mpa": benchmark.get("rmse_improvement_vs_dummy"),
        "nested_residual_95_coverage": residual95.get("empirical_coverage") if residual95 else None,
        "nested_residual_95_mean_width_mpa": residual95.get("mean_interval_width") if residual95 else None,
        "interpretation_status": interpretation.get("interpretation_status"),
        "top_exploratory_feature": interpretation.get("top_feature"),
        "conclusion": conclusion,
        "recommended_next_action": "Expand and independently curate the literature dataset before claiming predictive utility.",
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "not available"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def write_scientific_report(
    path: Path,
    project: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
    pipeline_status: dict[str, Any],
) -> None:
    uncertainty = summaries["uncertainty"]
    bootstrap95 = _interval(uncertainty, "bootstrap", 0.95)
    residual95 = _interval(uncertainty, "residual", 0.95)
    lines = [
        "# Scientific Pipeline Report",
        "",
        "## Executive summary",
        "",
        f"The dataset contains **{project['dataset_rows']}** literature formulations, with **{project['target_available']}** usable flexural-strength targets and **{project['missing_targets']}** missing targets.",
        "",
        f"The best evaluated non-dummy model was **{project['best_model']}**, with leave-one-out RMSE of **{_fmt(project['best_rmse_mpa'])} MPa**, MAE of **{_fmt(project['best_mae_mpa'])} MPa**, and R² of **{_fmt(project['best_r2'])}**.",
        "",
        f"**Main conclusion:** {project['conclusion']}",
        "",
        "## Reproducible workflow",
        "",
        "```text",
        "Literature CSV",
        "      ↓",
        "Scientific validation and normalization",
        "      ↓",
        "Exploratory data analysis",
        "      ↓",
        "Feature-group ablation",
        "      ↓",
        "Leak-free model benchmark",
        "      ↓",
        "Uncertainty calibration",
        "      ↓",
        "Guarded interpretability",
        "      ↓",
        "Final scientific report",
        "```",
        "",
        "## Dataset quality",
        "",
        f"- Validation status: **{project['validation_status']}**",
        f"- Rows: **{project['dataset_rows']}**",
        f"- Measured targets: **{project['target_available']}**",
        f"- Missing targets: **{project['missing_targets']}**",
        "",
        "## Predictive evaluation",
        "",
        f"- Best model: **{project['best_model']}**",
        f"- RMSE: **{_fmt(project['best_rmse_mpa'])} MPa**",
        f"- MAE: **{_fmt(project['best_mae_mpa'])} MPa**",
        f"- R²: **{_fmt(project['best_r2'])}**",
        f"- RMSE improvement versus dummy: **{_fmt(project['rmse_improvement_vs_dummy_mpa'])} MPa**",
        f"- Beats dummy baseline: **{_fmt(project['beats_dummy_rmse'])}**",
        "",
        "A negative or near-zero R² and failure to beat the dummy baseline mean that the current data do not support a reliable predictive claim.",
        "",
        "## Uncertainty",
        "",
    ]
    if bootstrap95:
        lines.append(
            f"- Bootstrap 95% coverage: **{float(bootstrap95['empirical_coverage']):.1%}**, mean width **{float(bootstrap95['mean_interval_width']):.1f} MPa**"
        )
    if residual95:
        lines.append(
            f"- Nested-residual 95% coverage: **{float(residual95['empirical_coverage']):.1%}**, mean width **{float(residual95['mean_interval_width']):.1f} MPa**"
        )
    lines.extend([
        "",
        "Coverage near the nominal level is desirable, but very wide intervals indicate low practical precision.",
        "",
        "## Interpretability guardrail",
        "",
        f"- Status: **{project['interpretation_status']}**",
        f"- Top ranked feature: **{project['top_exploratory_feature']}**",
        "",
        "Because the selected model does not outperform the baseline, feature rankings and effect curves are hypothesis-generating only. They must not be interpreted as causal materials-science findings.",
        "",
        "## Pipeline status",
        "",
        "| Stage | Status |",
        "|---|---|",
    ])
    for stage in STAGES:
        lines.append(f"| {stage.replace('_', ' ').title()} | {pipeline_status['stages'][stage]['status']} |")
    lines.extend([
        "",
        "## Recommended next action",
        "",
        project["recommended_next_action"],
        "",
        "## Reproducibility note",
        "",
        "All model comparisons use leave-one-out evaluation, with preprocessing fitted inside each training fold. No synthetic augmentation is used in evaluation. The reports are descriptive for this small literature dataset and should be re-evaluated after independent data expansion.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_stage(name: str, function: Callable[[], Any], status: dict[str, Any]) -> Any:
    try:
        result = function()
        status["stages"][name] = {"status": "complete"}
        return result
    except Exception as exc:
        status["stages"][name] = {"status": "failed", "error": str(exc)}
        raise


def generate_final_report(
    raw_csv: Path = Path("data/raw/original_dataset.csv"),
    processed_csv: Path = Path("data/processed/normalized_dataset.csv"),
    reports_root: Path = Path("reports"),
    output_dir: Path = Path("reports/final"),
    reuse_existing: bool = False,
    n_bootstrap: int = 200,
    interpret_repeats: int = 20,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "reuse_existing" if reuse_existing else "full_pipeline",
        "stages": {stage: {"status": "pending"} for stage in STAGES},
    }

    if reuse_existing:
        summaries = collect_summaries(reports_root)
        for stage in STAGES:
            status["stages"][stage] = {"status": "reused"}
    else:
        _run_stage("validation", lambda: build_scientific_dataset(raw_csv, processed_csv, reports_root / "data_validation"), status)
        _run_stage("eda", lambda: generate_eda(processed_csv, reports_root / "eda"), status)
        _run_stage("feature_selection", lambda: run_feature_selection(processed_csv, reports_root / "feature_selection"), status)
        _run_stage("model_benchmark", lambda: run_benchmark(processed_csv, reports_root / "model_benchmark"), status)
        _run_stage(
            "uncertainty",
            lambda: run_uncertainty(processed_csv, reports_root / "uncertainty", n_bootstrap=n_bootstrap),
            status,
        )
        _run_stage(
            "interpretability",
            lambda: run_interpretability(processed_csv, reports_root / "interpretability", repeats=interpret_repeats),
            status,
        )
        summaries = collect_summaries(reports_root)

    project = build_project_summary(summaries)
    status["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    status["overall_status"] = "complete"

    (output_dir / "project_summary.json").write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
    (output_dir / "pipeline_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    versions = _software_versions()
    (output_dir / "software_versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    reproducibility = {
        "validation": "LeaveOneOut",
        "preprocessing": "Fitted inside every training fold",
        "augmentation_in_evaluation": False,
        "random_seed": 42,
        "command": "dental-report",
        "python_executable": sys.executable,
    }
    (output_dir / "reproducibility.json").write_text(json.dumps(reproducibility, indent=2) + "\n", encoding="utf-8")
    write_scientific_report(output_dir / "scientific_report.md", project, summaries, status)
    return project


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the complete scientific pipeline and generate a final report.")
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/original_dataset.csv"))
    parser.add_argument("--processed-csv", type=Path, default=Path("data/processed/normalized_dataset.csv"))
    parser.add_argument("--reports-root", type=Path, default=Path("reports"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/final"))
    parser.add_argument("--reuse-existing", action="store_true", help="Build the final report from existing stage outputs.")
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--interpret-repeats", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    project = generate_final_report(
        raw_csv=args.raw_csv,
        processed_csv=args.processed_csv,
        reports_root=args.reports_root,
        output_dir=args.output_dir,
        reuse_existing=args.reuse_existing,
        n_bootstrap=args.n_bootstrap,
        interpret_repeats=args.interpret_repeats,
    )
    print("Final scientific report complete")
    print(f"Dataset: {project['dataset_rows']} rows, {project['target_available']} measured targets")
    print(f"Best model: {project['best_model']}")
    print(f"Best RMSE: {project['best_rmse_mpa']:.3f} MPa")
    print(f"Beats dummy baseline: {'yes' if project['beats_dummy_rmse'] else 'no'}")
    print(f"Conclusion: {project['conclusion']}")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
