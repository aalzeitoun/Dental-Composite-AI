from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from dental_ai.feature_selection import TARGET, experiment_feature_sets

DEFAULT_FEATURE_SET = "composition_without_morphology"


def benchmark_models(random_state: int = 42) -> Dict[str, object]:
    """Fixed, transparent model zoo suitable for a tiny regression dataset.

    Hyperparameters are deliberately pre-specified. The benchmark does not tune
    them on the same leave-one-out predictions used for reporting performance.
    """
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "ridge_alpha_1": Ridge(alpha=1.0),
        "ridge_alpha_10": Ridge(alpha=10.0),
        "ridge_alpha_100": Ridge(alpha=100.0),
        "elastic_net": ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=20000, random_state=random_state),
        "bayesian_ridge": BayesianRidge(),
        "svr_linear": SVR(kernel="linear", C=1.0, epsilon=0.1),
        "svr_rbf": SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1),
        "gaussian_process_rbf": GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, constant_value_bounds="fixed")
            * RBF(length_scale=1.0, length_scale_bounds="fixed")
            + WhiteKernel(noise_level=1.0, noise_level_bounds="fixed"),
            normalize_y=True,
            optimizer=None,
            random_state=random_state,
        ),
        "gaussian_process_matern": GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, constant_value_bounds="fixed")
            * Matern(length_scale=1.0, length_scale_bounds="fixed", nu=1.5)
            + WhiteKernel(noise_level=1.0, noise_level_bounds="fixed"),
            normalize_y=True,
            optimizer=None,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=30,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=random_state,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=30,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=random_state,
            n_jobs=1,
        ),
    }


def _pipeline(columns: Sequence[str], model: object) -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        [("numeric", numeric, list(columns))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", preprocess), ("model", clone(model))])


def evaluate_model_zoo(
    df: pd.DataFrame,
    columns: Sequence[str],
    target: str = TARGET,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.dropna(subset=[target]).reset_index(drop=True)
    if len(work) < 5:
        raise ValueError("At least five target observations are required for benchmarking.")
    missing = [column for column in columns if column not in work.columns]
    if missing:
        raise ValueError(f"Missing requested feature columns: {missing}")
    if not columns:
        raise ValueError("At least one feature column is required.")

    X = work[list(columns)]
    y = work[target].astype(float).to_numpy()
    loo = LeaveOneOut()
    metric_rows: List[dict] = []
    prediction_rows: List[dict] = []

    for model_name, model in benchmark_models(random_state).items():
        oof = np.full(len(work), np.nan, dtype=float)
        fold_errors: List[str] = []
        for fold, (train_idx, test_idx) in enumerate(loo.split(X), start=1):
            estimator = _pipeline(columns, model)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    estimator.fit(X.iloc[train_idx], y[train_idx])
                    prediction = float(estimator.predict(X.iloc[test_idx])[0])
            except Exception as exc:  # robust report generation, while preserving audit trail
                prediction = float(np.mean(y[train_idx]))
                fold_errors.append(f"fold_{fold}: {type(exc).__name__}: {exc}")
            oof[test_idx[0]] = prediction

        rmse = float(mean_squared_error(y, oof) ** 0.5)
        mae = float(mean_absolute_error(y, oof))
        metric_rows.append(
            {
                "model": model_name,
                "n_samples": int(len(y)),
                "n_features": int(len(columns)),
                "mae": mae,
                "rmse": rmse,
                "r2": float(r2_score(y, oof)),
                "median_absolute_error": float(np.median(np.abs(y - oof))),
                "max_absolute_error": float(np.max(np.abs(y - oof))),
                "fold_error_count": len(fold_errors),
                "fold_errors": " | ".join(fold_errors),
            }
        )
        for index, prediction in enumerate(oof):
            prediction_rows.append(
                {
                    "model": model_name,
                    "record_id": work.loc[index, "record_id"] if "record_id" in work else index,
                    "actual": float(y[index]),
                    "predicted": float(prediction),
                    "residual": float(y[index] - prediction),
                    "absolute_error": float(abs(y[index] - prediction)),
                }
            )

    metrics = pd.DataFrame(metric_rows)
    dummy_rmse = float(metrics.loc[metrics["model"] == "dummy_mean", "rmse"].iloc[0])
    dummy_mae = float(metrics.loc[metrics["model"] == "dummy_mean", "mae"].iloc[0])
    metrics["rmse_improvement_vs_dummy"] = dummy_rmse - metrics["rmse"]
    metrics["mae_improvement_vs_dummy"] = dummy_mae - metrics["mae"]
    metrics["beats_dummy_rmse"] = metrics["rmse"] < dummy_rmse
    metrics["rank_rmse"] = metrics["rmse"].rank(method="min").astype(int)
    metrics = metrics.sort_values(["rmse", "mae", "model"]).reset_index(drop=True)
    return metrics, pd.DataFrame(prediction_rows)


def _write_report(path: Path, metrics: pd.DataFrame, feature_set: str, columns: Sequence[str]) -> None:
    non_dummy = metrics[metrics["model"] != "dummy_mean"]
    best = non_dummy.iloc[0]
    dummy = metrics[metrics["model"] == "dummy_mean"].iloc[0]
    winners = non_dummy[non_dummy["beats_dummy_rmse"]]
    lines = [
        "# Small-Data Model Benchmark",
        "",
        "## Evaluation protocol",
        "",
        f"- Feature set: `{feature_set}` ({len(columns)} features)",
        f"- Target observations: **{int(metrics['n_samples'].iloc[0])}**",
        "- Validation: **leave-one-composite-out**",
        "- Imputation and scaling: fitted **inside each fold**",
        "- Hyperparameters: fixed before evaluation; no tuning on reported predictions",
        "- Data augmentation: none",
        "",
        "## Baseline",
        "",
        f"- Dummy mean RMSE: **{dummy['rmse']:.3f} MPa**",
        f"- Dummy mean MAE: **{dummy['mae']:.3f} MPa**",
        "",
        "## Best non-dummy configuration",
        "",
        f"- Model: `{best['model']}`",
        f"- RMSE: **{best['rmse']:.3f} MPa**",
        f"- MAE: **{best['mae']:.3f} MPa**",
        f"- R²: **{best['r2']:.3f}**",
        f"- RMSE improvement versus dummy: **{best['rmse_improvement_vs_dummy']:+.3f} MPa**",
        "",
        "## Scientific interpretation",
        "",
    ]
    if winners.empty:
        lines.extend(
            [
                "No candidate model beats the mean baseline on leave-one-out RMSE.",
                "The current dataset does not support a claim of useful out-of-sample prediction.",
            ]
        )
    else:
        lines.extend(
            [
                f"{len(winners)} candidate model(s) beat the mean baseline on leave-one-out RMSE.",
                "Because model selection and reporting use the same small dataset, this is exploratory evidence only.",
                "A nested or external validation set is required before making a performance claim.",
            ]
        )
    lines.extend(
        [
            "",
            "## Ranked models",
            "",
            "| Rank | Model | RMSE | MAE | R² | ΔRMSE vs dummy | Beats dummy |",
            "|---:|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for _, row in metrics.iterrows():
        lines.append(
            f"| {int(row['rank_rmse'])} | `{row['model']}` | {row['rmse']:.3f} | {row['mae']:.3f} | "
            f"{row['r2']:.3f} | {row['rmse_improvement_vs_dummy']:+.3f} | "
            f"{'yes' if row['beats_dummy_rmse'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            "Interpretability should only be promoted to a scientific conclusion after a model demonstrates stable improvement over the baseline under independent or nested validation.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(
    input_path: Path,
    output_dir: Path,
    feature_set: str = DEFAULT_FEATURE_SET,
    random_state: int = 42,
) -> dict:
    df = pd.read_csv(input_path)
    feature_sets = experiment_feature_sets(df)
    if feature_set not in feature_sets:
        available = ", ".join(sorted(feature_sets))
        raise ValueError(f"Unknown feature set '{feature_set}'. Available: {available}")
    columns = feature_sets[feature_set]
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics, predictions = evaluate_model_zoo(df, columns, random_state=random_state)
    metrics.to_csv(output_dir / "model_rankings.csv", index=False)
    predictions.to_csv(output_dir / "oof_predictions.csv", index=False)
    pd.DataFrame({"feature": columns}).to_csv(output_dir / "benchmark_features.csv", index=False)
    _write_report(output_dir / "model_benchmark_report.md", metrics, feature_set, columns)

    best = metrics[metrics["model"] != "dummy_mean"].iloc[0]
    summary = {
        "feature_set": feature_set,
        "n_features": len(columns),
        "n_samples": int(metrics["n_samples"].iloc[0]),
        "best_model": str(best["model"]),
        "best_rmse": float(best["rmse"]),
        "best_mae": float(best["mae"]),
        "best_r2": float(best["r2"]),
        "rmse_improvement_vs_dummy": float(best["rmse_improvement_vs_dummy"]),
        "beats_dummy_rmse": bool(best["beats_dummy_rmse"]),
        "models_evaluated": int(len(metrics)),
    }
    (output_dir / "model_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark small-data regression models leak-free.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/normalized_dataset.csv"),
        help="Normalized input CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/model_benchmark"),
        help="Directory for benchmark artifacts.",
    )
    parser.add_argument(
        "--feature-set",
        default=DEFAULT_FEATURE_SET,
        help="Domain-defined feature set from the feature-selection module.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_benchmark(args.input, args.output_dir, args.feature_set, args.random_state)
    print("Model benchmark complete")
    print(f"Feature set: {summary['feature_set']} ({summary['n_features']} features)")
    print(f"Models evaluated: {summary['models_evaluated']}")
    print(f"Best model: {summary['best_model']}")
    print(f"Best RMSE: {summary['best_rmse']:.3f} MPa")
    print(f"Beats dummy RMSE: {'yes' if summary['beats_dummy_rmse'] else 'no'}")


if __name__ == "__main__":
    main()
