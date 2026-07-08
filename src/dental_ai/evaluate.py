from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .features import add_conservative_text_flags
from .parse_measurements import add_parsed_measurement_columns


def load_modeling_table(input_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df = add_parsed_measurement_columns(df)
    df = add_conservative_text_flags(df)
    df = df.dropna(subset=["flexural_strength_mean"]).reset_index(drop=True)
    df["original_sample_id"] = np.arange(len(df), dtype=int)
    return df


def feature_sets() -> Dict[str, List[str]]:
    """Named feature sets for small-data ablation experiments."""
    filler_numeric = [
        "filler_wt_pct",
        "filler_vol_pct",
        "missing_filler_wt",
        "missing_filler_vol",
    ]
    morphology = [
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
    ]
    monomer = [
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
    ]
    filler_chemistry = [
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
    ]
    property_assisted = [
        "hardness_mean",
        "hardness_sd",
        "elastic_modulus_mean",
        "elastic_modulus_sd",
    ]

    composition_minimal = filler_numeric + morphology
    composition_text = composition_minimal + monomer + filler_chemistry
    return {
        "filler_numeric_only": filler_numeric,
        "composition_minimal": composition_minimal,
        "composition_text_descriptors": composition_text,
        "property_assisted": composition_text + property_assisted,
    }


def make_preprocessor(columns: Iterable[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipe, list(columns))],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_zoo(random_state: int = 42) -> Dict[str, object]:
    kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(
        length_scale=1.0, length_scale_bounds="fixed"
    ) + WhiteKernel(noise_level=1.0, noise_level_bounds="fixed")
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge_alpha_1": Ridge(alpha=1.0),
        "ridge_alpha_10": Ridge(alpha=10.0),
        "bayesian_ridge": BayesianRidge(),
        "huber": HuberRegressor(alpha=0.01, epsilon=1.35, max_iter=1000),
        "svr_rbf": SVR(C=1.0, epsilon=0.1, kernel="rbf"),
        "gpr_fixed_kernel": GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,
            normalize_y=True,
            random_state=random_state,
        ),
    }


def evaluate_feature_set(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_col: str = "flexural_strength_mean",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = df[feature_columns]
    y = df[target_col].astype(float).to_numpy()

    rows = []
    predictions = []
    loo = LeaveOneOut()

    for model_name, model in model_zoo().items():
        oof = np.zeros_like(y, dtype=float)
        fold_errors = []
        for fold, (train_idx, test_idx) in enumerate(loo.split(X), start=1):
            pipe = Pipeline(
                steps=[
                    ("preprocess", make_preprocessor(feature_columns)),
                    ("model", clone(model)),
                ]
            )
            try:
                pipe.fit(X.iloc[train_idx], y[train_idx])
                pred = float(pipe.predict(X.iloc[test_idx])[0])
            except Exception as exc:  # keep evaluation robust on tiny-data failures
                pred = float(np.mean(y[train_idx]))
                fold_errors.append(f"fold_{fold}: {type(exc).__name__}: {exc}")
            oof[test_idx[0]] = pred

        mae = mean_absolute_error(y, oof)
        rmse = mean_squared_error(y, oof) ** 0.5
        r2 = r2_score(y, oof)
        rows.append(
            {
                "model": model_name,
                "n_samples": len(y),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "fold_errors": " | ".join(fold_errors),
            }
        )
        for i, pred in enumerate(oof):
            predictions.append(
                {
                    "model": model_name,
                    "sample_index": int(i),
                    "composite": df.loc[i, "Composite"],
                    "manufacturer": df.loc[i, "Manufacturer"],
                    "actual": float(y[i]),
                    "predicted": float(pred),
                    "residual": float(y[i] - pred),
                }
            )

    metrics = pd.DataFrame(rows).sort_values(["rmse", "mae"]).reset_index(drop=True)
    pred_df = pd.DataFrame(predictions)
    return metrics, pred_df


def run(input_path: str | Path, output_dir: str | Path) -> Dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_modeling_table(input_path)
    df.to_csv(output_dir / "modeling_table.csv", index=False)

    all_metrics = []
    for set_name, cols in feature_sets().items():
        metrics, preds = evaluate_feature_set(df, cols)
        metrics.insert(0, "feature_set", set_name)
        preds.insert(0, "feature_set", set_name)
        metrics.to_csv(output_dir / f"metrics_{set_name}.csv", index=False)
        preds.to_csv(output_dir / f"oof_predictions_{set_name}.csv", index=False)
        all_metrics.append(metrics)

    summary = pd.concat(all_metrics, ignore_index=True)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)

    payload = {
        "n_raw_rows_with_target": int(len(df)),
        "target": "flexural_strength_mean",
        "validation": "LeaveOneOut; preprocessing is fit inside each fold",
        "augmentation": "none",
        "best_by_rmse": summary.sort_values("rmse").head(10).to_dict(orient="records"),
    }
    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free small-data validation for dental composites.")
    parser.add_argument("--input", default="data/raw/original_dataset.csv")
    parser.add_argument("--out", default="reports/leak_free_validation")
    args = parser.parse_args()
    payload = run(args.input, args.out)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
