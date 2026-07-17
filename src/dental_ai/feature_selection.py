from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "flexural_strength_mean_mpa"


def feature_groups() -> Dict[str, List[str]]:
    """Domain-defined feature groups used for transparent ablation studies."""
    return {
        "filler_amount": [
            "filler_wt_pct",
            "filler_vol_pct",
            "missing_filler_wt",
            "missing_filler_vol",
            "filler_pct_warning",
        ],
        "morphology": [
            "morph_has_nano",
            "morph_has_micro",
            "morph_has_hybrid",
            "morph_has_cluster",
            "morph_has_prepolymer",
            "morph_is_flowable",
            "morph_is_bulk_fill",
            "particle_size_min_nm",
            "particle_size_max_nm",
            "particle_size_known",
        ],
        "monomer": [
            "monomer_known",
            "monomer_descriptor_count",
            "monomer_has_base_resin",
            "monomer_has_diluent",
            "monomer_has_bis_gma",
            "monomer_has_bis_ema",
            "monomer_has_udma",
            "monomer_has_tegdma",
            "monomer_has_ebpdma_ebpadma",
            "monomer_has_pmma",
            "monomer_has_silorane_epoxy",
            "monomer_has_methacrylate_silane",
        ],
        "filler_chemistry": [
            "filler_known",
            "filler_chemistry_count",
            "filler_is_radiopaque_chemistry",
            "filler_has_silica_sio2",
            "filler_has_zirconia_zr",
            "filler_has_barium_ba",
            "filler_has_aluminum_alumina_al",
            "filler_has_boron_b",
            "filler_has_fluoride_f",
            "filler_has_ytterbium_yb",
            "filler_has_quartz",
            "filler_has_glass",
            "filler_has_fiber",
            "filler_has_titanium_tio2",
            "filler_has_zinc_zno",
        ],
        "measured_properties": [
            "hardness_mean_n_per_mm2",
            "hardness_sd_n_per_mm2",
            "elastic_modulus_mean_gpa",
            "elastic_modulus_sd_gpa",
        ],
    }


def available_groups(df: pd.DataFrame) -> Dict[str, List[str]]:
    return {
        name: [column for column in columns if column in df.columns]
        for name, columns in feature_groups().items()
    }


def _flatten(groups: Mapping[str, Sequence[str]], names: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for name in names:
        for column in groups[name]:
            if column not in seen:
                seen.add(column)
                result.append(column)
    return result


def experiment_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Build cumulative and leave-one-group-out feature sets.

    The ordering is intentionally domain-driven rather than selected on the full
    target data, which avoids using the evaluation target to define the search.
    """
    groups = available_groups(df)
    composition_groups = ["filler_amount", "morphology", "monomer", "filler_chemistry"]
    sets: Dict[str, List[str]] = {
        "filler_amount_only": _flatten(groups, ["filler_amount"]),
        "composition_minimal": _flatten(groups, ["filler_amount", "morphology"]),
        "composition_all": _flatten(groups, composition_groups),
        "property_assisted": _flatten(groups, composition_groups + ["measured_properties"]),
    }
    for omitted in composition_groups:
        kept = [name for name in composition_groups if name != omitted]
        sets[f"composition_without_{omitted}"] = _flatten(groups, kept)
    return {name: columns for name, columns in sets.items() if columns}


def model_zoo(random_state: int = 42) -> Dict[str, object]:
    del random_state  # retained for a stable public API
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge_alpha_1": Ridge(alpha=1.0),
        "ridge_alpha_10": Ridge(alpha=10.0),
        "bayesian_ridge": BayesianRidge(),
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


def evaluate_feature_set(
    df: pd.DataFrame,
    columns: Sequence[str],
    target: str = TARGET,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.dropna(subset=[target]).reset_index(drop=True)
    if len(work) < 3:
        raise ValueError("At least three target observations are required.")
    if not columns:
        raise ValueError("At least one feature column is required.")

    X = work[list(columns)]
    y = work[target].astype(float).to_numpy()
    loo = LeaveOneOut()
    metric_rows: List[dict] = []
    prediction_rows: List[dict] = []

    for model_name, model in model_zoo().items():
        oof = np.full(len(work), np.nan, dtype=float)
        errors: List[str] = []
        for fold, (train_idx, test_idx) in enumerate(loo.split(X), start=1):
            estimator = _pipeline(columns, model)
            try:
                estimator.fit(X.iloc[train_idx], y[train_idx])
                prediction = float(estimator.predict(X.iloc[test_idx])[0])
            except Exception as exc:
                prediction = float(np.mean(y[train_idx]))
                errors.append(f"fold_{fold}: {type(exc).__name__}: {exc}")
            oof[test_idx[0]] = prediction

        metric_rows.append(
            {
                "model": model_name,
                "n_samples": int(len(y)),
                "n_features": int(len(columns)),
                "mae": float(mean_absolute_error(y, oof)),
                "rmse": float(mean_squared_error(y, oof) ** 0.5),
                "r2": float(r2_score(y, oof)),
                "fold_errors": " | ".join(errors),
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
                }
            )

    metrics = pd.DataFrame(metric_rows).sort_values(["rmse", "mae"]).reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows)
    return metrics, predictions


def _build_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    dummy = (
        summary[summary["model"] == "dummy_mean"]
        .set_index("feature_set")[["rmse", "mae"]]
        .rename(columns={"rmse": "dummy_rmse", "mae": "dummy_mae"})
    )
    real = summary[summary["model"] != "dummy_mean"].copy()
    real = real.join(dummy, on="feature_set")
    real["rmse_improvement_vs_dummy"] = real["dummy_rmse"] - real["rmse"]
    real["mae_improvement_vs_dummy"] = real["dummy_mae"] - real["mae"]
    real["beats_dummy_rmse"] = real["rmse_improvement_vs_dummy"] > 0
    return real.sort_values(["rmse", "mae"]).reset_index(drop=True)


def _write_markdown(
    path: Path,
    df: pd.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    comparison: pd.DataFrame,
) -> None:
    best = comparison.iloc[0]
    beats = comparison[comparison["beats_dummy_rmse"]]
    lines = [
        "# Feature Selection and Ablation Report",
        "",
        "## Validation design",
        "",
        f"- Original target observations: **{df[TARGET].notna().sum()}**",
        "- Validation: **leave-one-composite-out**",
        "- Imputation and scaling: fitted **inside each fold**",
        "- Augmentation: **none**",
        "- Selection interpretation: exploratory because the dataset is very small",
        "",
        "## Feature sets",
        "",
    ]
    for name, columns in feature_sets.items():
        lines.append(f"- `{name}`: {len(columns)} features")
    lines.extend(
        [
            "",
            "## Best observed configuration",
            "",
            f"- Feature set: `{best['feature_set']}`",
            f"- Model: `{best['model']}`",
            f"- RMSE: **{best['rmse']:.3f} MPa**",
            f"- MAE: **{best['mae']:.3f} MPa**",
            f"- R²: **{best['r2']:.3f}**",
            f"- RMSE change versus dummy: **{best['rmse_improvement_vs_dummy']:+.3f} MPa**",
            "",
            "## Interpretation",
            "",
        ]
    )
    if beats.empty:
        lines.append(
            "No non-dummy configuration beats the mean baseline on RMSE. "
            "Feature rankings should therefore not be presented as validated scientific importance."
        )
    else:
        lines.append(
            f"{len(beats)} model/feature-set configurations beat their mean baseline on RMSE, "
            "but the small sample size means these differences require confirmation on more data."
        )
    lines.extend(
        [
            "",
            "## Ranked configurations",
            "",
            comparison[
                [
                    "feature_set",
                    "model",
                    "n_features",
                    "rmse",
                    "mae",
                    "r2",
                    "rmse_improvement_vs_dummy",
                    "beats_dummy_rmse",
                ]
            ]
            .head(20)
            .to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    input_path: str | Path = "data/processed/normalized_dataset.csv",
    output_dir: str | Path = "reports/feature_selection",
) -> Dict[str, object]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    sets = experiment_feature_sets(df)
    all_metrics: List[pd.DataFrame] = []

    manifest_rows = []
    for set_name, columns in sets.items():
        metrics, predictions = evaluate_feature_set(df, columns)
        metrics.insert(0, "feature_set", set_name)
        predictions.insert(0, "feature_set", set_name)
        metrics.to_csv(output_dir / f"metrics_{set_name}.csv", index=False)
        predictions.to_csv(output_dir / f"oof_predictions_{set_name}.csv", index=False)
        all_metrics.append(metrics)
        manifest_rows.extend(
            {"feature_set": set_name, "feature": column, "position": position}
            for position, column in enumerate(columns, start=1)
        )

    summary = pd.concat(all_metrics, ignore_index=True)
    comparison = _build_comparison(summary)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    comparison.to_csv(output_dir / "ranked_configurations.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(output_dir / "feature_set_manifest.csv", index=False)
    _write_markdown(output_dir / "feature_selection_report.md", df, sets, comparison)

    best = comparison.iloc[0].to_dict()
    payload = {
        "input": str(input_path),
        "target": TARGET,
        "n_target_rows": int(df[TARGET].notna().sum()),
        "validation": "LeaveOneOut; all preprocessing fitted inside each fold",
        "augmentation": "none",
        "best_configuration": best,
        "n_non_dummy_configurations_beating_baseline": int(comparison["beats_dummy_rmse"].sum()),
        "caution": "Exploratory ranking only; confirm on an expanded external dataset.",
    }
    (output_dir / "feature_selection_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free feature-group selection and ablation.")
    parser.add_argument("--input", default="data/processed/normalized_dataset.csv")
    parser.add_argument("--out", default="reports/feature_selection")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.out), indent=2, default=str))


if __name__ == "__main__":
    main()
