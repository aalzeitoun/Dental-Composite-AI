from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

from dental_ai.feature_selection import TARGET, experiment_feature_sets
from dental_ai.model_benchmark import DEFAULT_FEATURE_SET, _pipeline, benchmark_models

DEFAULT_MODEL = "gaussian_process_matern"
DEFAULT_BOOTSTRAPS = 200
DEFAULT_LEVELS = (0.80, 0.95)


def _validate_levels(levels: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(level) for level in levels)
    if not values or any(level <= 0.0 or level >= 1.0 for level in values):
        raise ValueError("Interval levels must be between 0 and 1.")
    if len(set(values)) != len(values):
        raise ValueError("Interval levels must be unique.")
    return tuple(sorted(values))


def bootstrap_loo_intervals(
    df: pd.DataFrame,
    columns: Sequence[str],
    model_name: str = DEFAULT_MODEL,
    target: str = TARGET,
    n_bootstrap: int = DEFAULT_BOOTSTRAPS,
    levels: Sequence[float] = DEFAULT_LEVELS,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate out-of-fold prediction intervals by bootstrapping each LOO training set.

    The held-out observation is never used for preprocessing, fitting, or bootstrap
    resampling. These are empirical bootstrap intervals, not guaranteed-coverage
    conformal intervals, and should be interpreted as exploratory uncertainty.
    """
    if n_bootstrap < 20:
        raise ValueError("At least 20 bootstrap replicates are required.")
    levels = _validate_levels(levels)
    models = benchmark_models(random_state)
    if model_name not in models or model_name == "dummy_mean":
        available = ", ".join(name for name in models if name != "dummy_mean")
        raise ValueError(f"Unknown uncertainty model '{model_name}'. Available: {available}")

    work = df.dropna(subset=[target]).reset_index(drop=True)
    if len(work) < 6:
        raise ValueError("At least six target observations are required.")
    missing = [column for column in columns if column not in work.columns]
    if missing:
        raise ValueError(f"Missing requested feature columns: {missing}")
    if not columns:
        raise ValueError("At least one feature column is required.")

    X = work[list(columns)]
    y = work[target].astype(float).to_numpy()
    rng = np.random.default_rng(random_state)
    rows: list[dict] = []

    for fold, (train_idx, test_idx) in enumerate(LeaveOneOut().split(X), start=1):
        base = _pipeline(columns, models[model_name])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base.fit(X.iloc[train_idx], y[train_idx])
            point_prediction = float(base.predict(X.iloc[test_idx])[0])

        # Nested residual calibration: every calibration residual is produced by
        # an inner leave-one-out model fitted only on the outer training set.
        inner_predictions = np.full(len(train_idx), np.nan, dtype=float)
        inner_X = X.iloc[train_idx].reset_index(drop=True)
        inner_y = y[train_idx]
        for inner_train, inner_test in LeaveOneOut().split(inner_X):
            inner_estimator = _pipeline(columns, clone(models[model_name]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                inner_estimator.fit(inner_X.iloc[inner_train], inner_y[inner_train])
                inner_predictions[inner_test[0]] = float(inner_estimator.predict(inner_X.iloc[inner_test])[0])
        calibration_errors = np.abs(inner_y - inner_predictions)

        bootstrap_predictions: list[float] = []
        failed = 0
        for _ in range(n_bootstrap):
            sampled_positions = rng.integers(0, len(train_idx), size=len(train_idx))
            sampled_idx = train_idx[sampled_positions]
            estimator = _pipeline(columns, clone(models[model_name]))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    estimator.fit(X.iloc[sampled_idx], y[sampled_idx])
                    bootstrap_predictions.append(float(estimator.predict(X.iloc[test_idx])[0]))
            except Exception:
                failed += 1

        if len(bootstrap_predictions) < max(10, n_bootstrap // 2):
            raise RuntimeError(
                f"Too many bootstrap failures in fold {fold}: "
                f"{failed}/{n_bootstrap}."
            )

        distribution = np.asarray(bootstrap_predictions, dtype=float)
        row = {
            "fold": fold,
            "record_id": work.loc[test_idx[0], "record_id"] if "record_id" in work else int(test_idx[0]),
            "actual": float(y[test_idx[0]]),
            "predicted": point_prediction,
            "residual": float(y[test_idx[0]] - point_prediction),
            "absolute_error": float(abs(y[test_idx[0]] - point_prediction)),
            "bootstrap_mean": float(np.mean(distribution)),
            "bootstrap_sd": float(np.std(distribution, ddof=1)),
            "bootstrap_replicates": int(len(distribution)),
            "bootstrap_failures": int(failed),
        }
        for level in levels:
            alpha = 1.0 - level
            suffix = str(int(round(level * 100)))
            row[f"bootstrap_lower_{suffix}"] = float(np.quantile(distribution, alpha / 2.0))
            row[f"bootstrap_upper_{suffix}"] = float(np.quantile(distribution, 1.0 - alpha / 2.0))
            # Finite-sample conservative quantile based only on inner-fold errors.
            rank = min(len(calibration_errors), int(np.ceil((len(calibration_errors) + 1) * level)))
            radius = float(np.partition(calibration_errors, rank - 1)[rank - 1])
            row[f"residual_lower_{suffix}"] = point_prediction - radius
            row[f"residual_upper_{suffix}"] = point_prediction + radius
            row[f"residual_radius_{suffix}"] = radius
        rows.append(row)

    predictions = pd.DataFrame(rows)
    metrics_rows: list[dict] = []
    for method in ("bootstrap", "residual"):
        for level in levels:
            suffix = str(int(round(level * 100)))
            lower = predictions[f"{method}_lower_{suffix}"]
            upper = predictions[f"{method}_upper_{suffix}"]
            covered = (predictions["actual"] >= lower) & (predictions["actual"] <= upper)
            metrics_rows.append(
                {
                    "method": method,
                    "nominal_level": level,
                    "empirical_coverage": float(covered.mean()),
                    "coverage_gap": float(covered.mean() - level),
                    "mean_interval_width": float((upper - lower).mean()),
                    "median_interval_width": float((upper - lower).median()),
                    "n_samples": int(len(predictions)),
                }
            )
    metrics = pd.DataFrame(metrics_rows)
    return predictions, metrics


def _summary(predictions: pd.DataFrame, metrics: pd.DataFrame, model_name: str, feature_set: str, columns: Sequence[str], n_bootstrap: int) -> dict:
    y = predictions["actual"].to_numpy()
    p = predictions["predicted"].to_numpy()
    uncertainty_error_corr = predictions[["bootstrap_sd", "absolute_error"]].corr(method="spearman").iloc[0, 1]
    return {
        "model": model_name,
        "feature_set": feature_set,
        "n_features": len(columns),
        "n_samples": int(len(predictions)),
        "bootstrap_replicates_requested": int(n_bootstrap),
        "rmse": float(mean_squared_error(y, p) ** 0.5),
        "mae": float(mean_absolute_error(y, p)),
        "r2": float(r2_score(y, p)),
        "mean_bootstrap_sd": float(predictions["bootstrap_sd"].mean()),
        "spearman_uncertainty_vs_absolute_error": None if pd.isna(uncertainty_error_corr) else float(uncertainty_error_corr),
        "intervals": metrics.to_dict(orient="records"),
    }


def _write_report(path: Path, summary: dict) -> None:
    corr = summary["spearman_uncertainty_vs_absolute_error"]
    corr_text = "not estimable" if corr is None else f"{corr:.3f}"
    lines = [
        "# Bootstrap Uncertainty Report",
        "",
        "## Protocol",
        "",
        f"- Model: `{summary['model']}`",
        f"- Feature set: `{summary['feature_set']}` ({summary['n_features']} features)",
        f"- Target observations: **{summary['n_samples']}**",
        "- Outer validation: **leave-one-composite-out**",
        f"- Bootstrap resamples per outer fold: **{summary['bootstrap_replicates_requested']}**",
        "- Preprocessing is refitted within every bootstrap sample",
        "- The held-out observation is excluded from all fitting and resampling",
        "",
        "## Point-prediction performance",
        "",
        f"- RMSE: **{summary['rmse']:.3f} MPa**",
        f"- MAE: **{summary['mae']:.3f} MPa**",
        f"- R²: **{summary['r2']:.3f}**",
        f"- Mean bootstrap prediction SD: **{summary['mean_bootstrap_sd']:.3f} MPa**",
        f"- Spearman correlation between estimated uncertainty and absolute error: **{corr_text}**",
        "",
        "## Interval calibration",
        "",
        "| Method | Nominal | Empirical coverage | Coverage gap | Mean width (MPa) | Median width (MPa) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["intervals"]:
        lines.append(
            f"| `{row['method']}` | {row['nominal_level']:.0%} | {row['empirical_coverage']:.1%} | "
            f"{row['coverage_gap']:+.1%} | {row['mean_interval_width']:.3f} | "
            f"{row['median_interval_width']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Scientific interpretation",
            "",
            "Bootstrap intervals quantify sensitivity to resampling the available training composites; "
            "nested residual intervals use inner leave-one-out errors to expose observed model error. "
            "Neither method guarantees future-sample coverage or compensates for literature bias, "
            "measurement heterogeneity, missing descriptors, or domain shift.",
            "",
            "With only 21 target observations, empirical coverage is itself highly uncertain. "
            "Use these outputs to expose uncertainty—not to claim clinical or materials-design reliability.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_intervals(predictions: pd.DataFrame, path: Path, level: int = 95) -> None:
    ordered = predictions.sort_values("actual").reset_index(drop=True)
    x = np.arange(len(ordered))
    lower = ordered[f"residual_lower_{level}"].to_numpy()
    upper = ordered[f"residual_upper_{level}"].to_numpy()
    predicted = ordered["predicted"].to_numpy()
    actual = ordered["actual"].to_numpy()
    yerr = np.vstack([predicted - lower, upper - predicted])
    yerr = np.maximum(yerr, 0.0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.errorbar(x, predicted, yerr=yerr, fmt="o", capsize=3, label=f"Prediction and {level}% nested residual interval")
    ax.scatter(x, actual, marker="x", s=45, label="Observed")
    ax.set_xlabel("Held-out composite (sorted by observed strength)")
    ax.set_ylabel("Flexural strength (MPa)")
    ax.set_title("Leave-one-out bootstrap prediction intervals")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_calibration(metrics: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for method, group in metrics.groupby("method"):
        ax.plot(group["nominal_level"], group["empirical_coverage"], marker="o", label=method)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Ideal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Nominal interval level")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Bootstrap interval calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_uncertainty(
    input_path: Path,
    output_dir: Path,
    feature_set: str = DEFAULT_FEATURE_SET,
    model_name: str = DEFAULT_MODEL,
    n_bootstrap: int = DEFAULT_BOOTSTRAPS,
    levels: Sequence[float] = DEFAULT_LEVELS,
    random_state: int = 42,
) -> dict:
    df = pd.read_csv(input_path)
    feature_sets = experiment_feature_sets(df)
    if feature_set not in feature_sets:
        available = ", ".join(sorted(feature_sets))
        raise ValueError(f"Unknown feature set '{feature_set}'. Available: {available}")
    columns = feature_sets[feature_set]
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions, metrics = bootstrap_loo_intervals(
        df,
        columns,
        model_name=model_name,
        n_bootstrap=n_bootstrap,
        levels=levels,
        random_state=random_state,
    )
    summary = _summary(predictions, metrics, model_name, feature_set, columns, n_bootstrap)
    predictions.to_csv(output_dir / "bootstrap_oof_predictions.csv", index=False)
    metrics.to_csv(output_dir / "interval_calibration.csv", index=False)
    pd.DataFrame({"feature": columns}).to_csv(output_dir / "uncertainty_features.csv", index=False)
    (output_dir / "uncertainty_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_report(output_dir / "uncertainty_report.md", summary)
    highest = int(round(max(_validate_levels(levels)) * 100))
    _plot_intervals(predictions, output_dir / "prediction_intervals.png", highest)
    _plot_calibration(metrics, output_dir / "interval_calibration.png")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate leak-free bootstrap prediction intervals.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/normalized_dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/uncertainty"))
    parser.add_argument("--feature-set", default=DEFAULT_FEATURE_SET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS))
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_uncertainty(
        args.input,
        args.output_dir,
        args.feature_set,
        args.model,
        args.n_bootstrap,
        args.levels,
        args.random_state,
    )
    print("Uncertainty analysis complete")
    print(f"Model: {summary['model']}")
    print(f"Samples: {summary['n_samples']}")
    print(f"RMSE: {summary['rmse']:.3f} MPa")
    for interval in summary["intervals"]:
        print(
            f"{interval['method']} {interval['nominal_level']:.0%} interval coverage: "
            f"{interval['empirical_coverage']:.1%}"
        )


if __name__ == "__main__":
    main()
