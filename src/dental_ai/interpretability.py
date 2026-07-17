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
from sklearn.model_selection import RepeatedKFold

from dental_ai.feature_selection import TARGET, experiment_feature_sets
from dental_ai.model_benchmark import DEFAULT_FEATURE_SET, _pipeline, benchmark_models, evaluate_model_zoo

DEFAULT_MODEL = "gaussian_process_matern"


def cross_validated_permutation_importance(
    df: pd.DataFrame,
    columns: Sequence[str],
    model_name: str = DEFAULT_MODEL,
    target: str = TARGET,
    repeats: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Estimate feature importance by permuting held-out feature values.

    Preprocessing and the estimator are fitted only on each training fold. Feature
    values are permuted only in the corresponding held-out fold. The reported
    importance is the increase in test RMSE relative to unpermuted predictions.
    """
    work = df.dropna(subset=[target]).reset_index(drop=True)
    if len(work) < 10:
        raise ValueError("At least ten target observations are required.")
    if model_name not in benchmark_models(random_state):
        raise ValueError(f"Unknown model: {model_name}")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    X = work[list(columns)].copy()
    y = work[target].astype(float).to_numpy()
    n_splits = min(5, max(2, len(work) // 4))
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=3, random_state=random_state)
    rng = np.random.default_rng(random_state)

    base_sq_errors: list[float] = []
    perm_sq_errors: dict[str, list[float]] = {column: [] for column in columns}

    for train_idx, test_idx in cv.split(X):
        estimator = _pipeline(columns, benchmark_models(random_state)[model_name])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X.iloc[train_idx], y[train_idx])
            base_pred = estimator.predict(X.iloc[test_idx])
        base_sq_errors.extend(((y[test_idx] - base_pred) ** 2).tolist())

        X_test = X.iloc[test_idx].copy()
        for column in columns:
            for _ in range(repeats):
                permuted = X_test.copy()
                values = permuted[column].to_numpy(copy=True)
                rng.shuffle(values)
                permuted[column] = values
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    prediction = estimator.predict(permuted)
                perm_sq_errors[column].extend(((y[test_idx] - prediction) ** 2).tolist())

    baseline_rmse = float(np.sqrt(np.mean(base_sq_errors)))
    rows = []
    for column in columns:
        perm_rmse = float(np.sqrt(np.mean(perm_sq_errors[column])))
        rows.append(
            {
                "feature": column,
                "baseline_cv_rmse": baseline_rmse,
                "permuted_cv_rmse": perm_rmse,
                "rmse_increase": perm_rmse - baseline_rmse,
                "importance_positive": bool(perm_rmse > baseline_rmse),
            }
        )
    importance = pd.DataFrame(rows).sort_values("rmse_increase", ascending=False).reset_index(drop=True)
    metadata = {
        "model": model_name,
        "n_samples": int(len(work)),
        "n_features": int(len(columns)),
        "cv_splits": int(n_splits),
        "cv_repeats": 3,
        "permutation_repeats": int(repeats),
        "baseline_cv_rmse": baseline_rmse,
    }
    return importance, metadata


def _fit_full_model(df: pd.DataFrame, columns: Sequence[str], model_name: str, random_state: int):
    work = df.dropna(subset=[TARGET]).reset_index(drop=True)
    estimator = _pipeline(columns, benchmark_models(random_state)[model_name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(work[list(columns)], work[TARGET].astype(float))
    return work, estimator


def generate_effect_curves(
    df: pd.DataFrame,
    columns: Sequence[str],
    ranked_features: Sequence[str],
    output_dir: Path,
    model_name: str = DEFAULT_MODEL,
    random_state: int = 42,
    max_features: int = 3,
) -> pd.DataFrame:
    """Generate exploratory PDP-like averages and ICE curves.

    The model is fitted to all target-available records, so these curves describe
    the fitted model and are not independent evidence of generalization or cause.
    """
    work, estimator = _fit_full_model(df, columns, model_name, random_state)
    X = work[list(columns)].copy()
    rows: list[dict] = []
    selected = []
    for feature in ranked_features:
        if feature not in columns:
            continue
        observed = pd.to_numeric(X[feature], errors="coerce").dropna()
        if observed.nunique() >= 3:
            selected.append(feature)
        if len(selected) >= max_features:
            break

    for feature in selected:
        observed = pd.to_numeric(X[feature], errors="coerce").dropna()
        grid = np.unique(np.quantile(observed, np.linspace(0.05, 0.95, 20)))
        ice_matrix = []
        for value in grid:
            changed = X.copy()
            changed[feature] = value
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                predictions = estimator.predict(changed)
            ice_matrix.append(predictions)
            rows.append(
                {
                    "feature": feature,
                    "grid_value": float(value),
                    "mean_prediction_mpa": float(np.mean(predictions)),
                    "prediction_sd_mpa": float(np.std(predictions, ddof=1)),
                }
            )
        ice = np.asarray(ice_matrix).T

        plt.figure(figsize=(7, 5))
        for curve in ice:
            plt.plot(grid, curve, alpha=0.18, linewidth=0.8)
        plt.plot(grid, ice.mean(axis=0), linewidth=2.5, label="Average fitted response")
        plt.xlabel(feature)
        plt.ylabel("Predicted flexural strength (MPa)")
        plt.title(f"Exploratory ICE/PDP: {feature}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"effect_{feature}.png", dpi=180)
        plt.close()

    return pd.DataFrame(rows)


def _plot_importance(importance: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    plot_df = importance.head(top_n).sort_values("rmse_increase")
    plt.figure(figsize=(8, max(4, 0.35 * len(plot_df))))
    plt.barh(plot_df["feature"], plot_df["rmse_increase"])
    plt.axvline(0, linewidth=1)
    plt.xlabel("Increase in held-out RMSE after permutation (MPa)")
    plt.title("Cross-validated permutation importance")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _write_report(path: Path, summary: dict, importance: pd.DataFrame) -> None:
    top = importance.head(10)
    lines = [
        "# Model Interpretability Report",
        "",
        "## Guardrail",
        "",
        f"The selected model **{'beats' if summary['beats_dummy_rmse'] else 'does not beat'}** the leave-one-out mean baseline.",
        "Therefore all feature importance and effect plots in this report are **exploratory model diagnostics**, not scientific or causal conclusions.",
        "",
        "## Configuration",
        "",
        f"- Model: `{summary['model']}`",
        f"- Feature set: `{summary['feature_set']}`",
        f"- Samples: **{summary['n_samples']}**",
        f"- Features: **{summary['n_features']}**",
        f"- Model LOO RMSE: **{summary['model_loo_rmse']:.3f} MPa**",
        f"- Dummy LOO RMSE: **{summary['dummy_loo_rmse']:.3f} MPa**",
        "",
        "## Cross-validated permutation importance",
        "",
        "A feature is shuffled only in held-out folds. A positive RMSE increase means predictions became worse after shuffling that feature.",
        "",
        "| Rank | Feature | RMSE increase (MPa) |",
        "|---:|---|---:|",
    ]
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        lines.append(f"| {rank} | `{row['feature']}` | {row['rmse_increase']:+.3f} |")
    lines.extend(
        [
            "",
            "## Effect curves",
            "",
            "ICE curves show how the fitted model's prediction changes when one feature is varied while other recorded values are held fixed. The bold line is the average response. These curves are fitted on the full dataset and must not be interpreted as causal effects.",
            "",
            "## SHAP status",
            "",
            "SHAP is intentionally not a required dependency for this small project. The report prioritizes model-agnostic, cross-validated permutation importance. Optional SHAP analysis should only be promoted after a model demonstrates stable baseline improvement.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_interpretability(
    input_path: Path,
    output_dir: Path,
    feature_set: str = DEFAULT_FEATURE_SET,
    model_name: str = DEFAULT_MODEL,
    repeats: int = 20,
    random_state: int = 42,
) -> dict:
    df = pd.read_csv(input_path)
    feature_sets = experiment_feature_sets(df)
    if feature_set not in feature_sets:
        raise ValueError(f"Unknown feature set: {feature_set}")
    columns = feature_sets[feature_set]
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics, _ = evaluate_model_zoo(df, columns, random_state=random_state)
    selected = metrics.loc[metrics["model"] == model_name]
    if selected.empty:
        raise ValueError(f"Model {model_name!r} is not available in the benchmark model zoo.")
    selected_row = selected.iloc[0]
    dummy_row = metrics.loc[metrics["model"] == "dummy_mean"].iloc[0]

    importance, metadata = cross_validated_permutation_importance(
        df, columns, model_name=model_name, repeats=repeats, random_state=random_state
    )
    importance.to_csv(output_dir / "permutation_importance.csv", index=False)
    pd.DataFrame({"feature": columns}).to_csv(output_dir / "interpretability_features.csv", index=False)
    _plot_importance(importance, output_dir / "permutation_importance.png")

    effects = generate_effect_curves(
        df,
        columns,
        importance["feature"].tolist(),
        output_dir,
        model_name=model_name,
        random_state=random_state,
    )
    effects.to_csv(output_dir / "feature_effect_curves.csv", index=False)

    summary = {
        "feature_set": feature_set,
        "model": model_name,
        "n_samples": int(selected_row["n_samples"]),
        "n_features": int(len(columns)),
        "model_loo_rmse": float(selected_row["rmse"]),
        "dummy_loo_rmse": float(dummy_row["rmse"]),
        "beats_dummy_rmse": bool(selected_row["rmse"] < dummy_row["rmse"]),
        "top_feature": str(importance.iloc[0]["feature"]),
        "top_feature_rmse_increase": float(importance.iloc[0]["rmse_increase"]),
        "permutation_cv_rmse": float(metadata["baseline_cv_rmse"]),
        "effect_features_generated": sorted(effects["feature"].unique().tolist()) if not effects.empty else [],
        "interpretation_status": "supported" if selected_row["rmse"] < dummy_row["rmse"] else "exploratory_only",
    }
    (output_dir / "interpretability_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_report(output_dir / "interpretability_report.md", summary, importance)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate guarded model-interpretability diagnostics.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/normalized_dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/interpretability"))
    parser.add_argument("--feature-set", default=DEFAULT_FEATURE_SET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_interpretability(
        args.input, args.output_dir, args.feature_set, args.model, args.repeats, args.random_state
    )
    print("Interpretability analysis complete")
    print(f"Model: {summary['model']}")
    print(f"Top exploratory feature: {summary['top_feature']}")
    print(f"Status: {summary['interpretation_status']}")


if __name__ == "__main__":
    main()
