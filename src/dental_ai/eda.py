from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .schema import (
    ELASTIC_MODULUS_MEAN,
    FILLER_VOL_PCT,
    FILLER_WT_PCT,
    FLEXURAL_STRENGTH_MEAN,
    HARDNESS_MEAN,
    RAW_MANUFACTURER,
    RAW_TYPE,
    RECORD_ID,
)

CORE_NUMERIC = [
    FLEXURAL_STRENGTH_MEAN,
    FILLER_WT_PCT,
    FILLER_VOL_PCT,
    HARDNESS_MEAN,
    ELASTIC_MODULUS_MEAN,
]


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in CORE_NUMERIC if c in df.columns]
    if not columns:
        return pd.DataFrame()
    summary = df[columns].describe().T
    summary["missing"] = df[columns].isna().sum()
    summary["available"] = df[columns].notna().sum()
    return summary.reset_index(names="feature")


def target_correlations(df: pd.DataFrame) -> pd.DataFrame:
    if FLEXURAL_STRENGTH_MEAN not in df.columns:
        return pd.DataFrame(columns=["feature", "n", "pearson", "spearman"])
    rows: list[dict[str, object]] = []
    for feature in CORE_NUMERIC:
        if feature == FLEXURAL_STRENGTH_MEAN or feature not in df.columns:
            continue
        paired = df[[feature, FLEXURAL_STRENGTH_MEAN]].dropna()
        n = len(paired)
        pearson = paired[feature].corr(paired[FLEXURAL_STRENGTH_MEAN], method="pearson") if n >= 3 else np.nan
        spearman = paired[feature].corr(paired[FLEXURAL_STRENGTH_MEAN], method="spearman") if n >= 3 else np.nan
        rows.append({"feature": feature, "n": n, "pearson": pearson, "spearman": spearman})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["absolute_spearman"] = result["spearman"].abs()
        result = result.sort_values("absolute_spearman", ascending=False).drop(columns="absolute_spearman")
    return result


def _target_histogram(df: pd.DataFrame, path: Path) -> None:
    values = df[FLEXURAL_STRENGTH_MEAN].dropna()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=min(8, max(3, len(values) // 3)), edgecolor="black")
    ax.set_title("Flexural-strength distribution")
    ax.set_xlabel("Flexural strength (MPa)")
    ax.set_ylabel("Composite count")
    _save_figure(fig, path)


def _missingness_plot(df: pd.DataFrame, path: Path) -> None:
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0].head(20)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(missing.index[::-1], missing.values[::-1])
    ax.set_title("Missing values in normalized dataset")
    ax.set_xlabel("Missing row count")
    _save_figure(fig, path)


def _correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    columns = [c for c in CORE_NUMERIC if c in df.columns]
    corr = df[columns].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(columns)), labels=columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), labels=columns)
    ax.set_title("Spearman correlation matrix")
    fig.colorbar(image, ax=ax, label="Correlation")
    _save_figure(fig, path)


def _scatter(df: pd.DataFrame, feature: str, label: str, path: Path) -> None:
    paired = df[[feature, FLEXURAL_STRENGTH_MEAN]].dropna()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(paired[feature], paired[FLEXURAL_STRENGTH_MEAN])
    ax.set_title(f"{label} vs flexural strength")
    ax.set_xlabel(label)
    ax.set_ylabel("Flexural strength (MPa)")
    if len(paired) >= 3 and paired[feature].nunique() > 1:
        coefficient = np.polyfit(paired[feature], paired[FLEXURAL_STRENGTH_MEAN], 1)
        x = np.linspace(paired[feature].min(), paired[feature].max(), 100)
        ax.plot(x, coefficient[0] * x + coefficient[1], linestyle="--")
    _save_figure(fig, path)


def _category_plot(df: pd.DataFrame, column: str, title: str, path: Path) -> None:
    counts = df[column].fillna("Missing").astype(str).value_counts().head(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(counts.index[::-1], counts.values[::-1])
    ax.set_title(title)
    ax.set_xlabel("Composite count")
    _save_figure(fig, path)


def generate_eda(input_csv: Path, output_dir: Path) -> dict[str, object]:
    df = pd.read_csv(input_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    numeric = numeric_summary(df)
    correlations = target_correlations(df)
    missing = (
        df.isna().sum().rename("missing_count").to_frame()
        .assign(missing_fraction=lambda x: x["missing_count"] / len(df))
        .reset_index(names="column")
        .sort_values("missing_count", ascending=False)
    )

    numeric.to_csv(output_dir / "feature_statistics.csv", index=False)
    correlations.to_csv(output_dir / "target_correlations.csv", index=False)
    missing.to_csv(output_dir / "missingness.csv", index=False)

    _target_histogram(df, figures / "target_distribution.png")
    _missingness_plot(df, figures / "missing_values.png")
    _correlation_heatmap(df, figures / "correlation_heatmap.png")
    for feature, label, filename in [
        (FILLER_WT_PCT, "Filler content (wt%)", "filler_wt_vs_strength.png"),
        (FILLER_VOL_PCT, "Filler content (vol%)", "filler_vol_vs_strength.png"),
        (HARDNESS_MEAN, "Hardness (N/mm²)", "hardness_vs_strength.png"),
        (ELASTIC_MODULUS_MEAN, "Elastic modulus (GPa)", "modulus_vs_strength.png"),
    ]:
        if feature in df.columns:
            _scatter(df, feature, label, figures / filename)
    if RAW_MANUFACTURER in df.columns:
        _category_plot(df, RAW_MANUFACTURER, "Manufacturer representation", figures / "manufacturer_counts.png")
    if RAW_TYPE in df.columns:
        _category_plot(df, RAW_TYPE, "Composite-type representation", figures / "type_counts.png")

    target_available = int(df[FLEXURAL_STRENGTH_MEAN].notna().sum())
    duplicate_records = int(df.duplicated(subset=[c for c in [RAW_MANUFACTURER, "Composite"] if c in df.columns]).sum())
    mean_missing_fraction = float(df.isna().mean().mean())
    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "target_available": target_available,
        "missing_targets": int(len(df) - target_available),
        "duplicate_composite_records": duplicate_records,
        "mean_missing_fraction": mean_missing_fraction,
        "record_ids_unique": bool(df[RECORD_ID].is_unique) if RECORD_ID in df.columns else False,
        "strongest_numeric_signal": None,
        "recommendation": "Increase independent observations before relying on high-capacity models.",
    }
    if not correlations.empty and correlations["spearman"].notna().any():
        strongest = correlations.dropna(subset=["spearman"]).iloc[0]
        summary["strongest_numeric_signal"] = {
            "feature": str(strongest["feature"]),
            "n": int(strongest["n"]),
            "pearson": float(strongest["pearson"]),
            "spearman": float(strongest["spearman"]),
        }

    (output_dir / "dataset_health.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Exploratory Data Analysis",
        "",
        f"- Rows: **{summary['rows']}**",
        f"- Columns: **{summary['columns']}**",
        f"- Targets available: **{summary['target_available']}**",
        f"- Missing targets: **{summary['missing_targets']}**",
        f"- Duplicate composite records: **{summary['duplicate_composite_records']}**",
        f"- Mean cell missingness: **{summary['mean_missing_fraction']:.1%}**",
        "",
        "## Interpretation",
        "",
        "This report is descriptive, not evidence of causal relationships. Correlations are based on very small and incomplete paired samples and must be interpreted cautiously.",
        "",
        "## Numeric signal screening",
        "",
    ]
    if correlations.empty:
        lines.append("No numeric correlations could be calculated.")
    else:
        lines.append(correlations.to_markdown(index=False, floatfmt=".3f"))
    lines.extend([
        "",
        "## Recommendation",
        "",
        str(summary["recommendation"]),
    ])
    (output_dir / "dataset_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reproducible EDA from the normalized dental-composite dataset.")
    parser.add_argument("--input-csv", type=Path, default=Path("data/processed/normalized_dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eda"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_eda(args.input_csv, args.output_dir)
    print("EDA complete")
    print(f"Rows: {summary['rows']}")
    print(f"Target available: {summary['target_available']}")
    print(f"Mean missingness: {summary['mean_missing_fraction']:.1%}")
    if summary["strongest_numeric_signal"]:
        signal = summary["strongest_numeric_signal"]
        print(f"Strongest numeric signal: {signal['feature']} (Spearman={signal['spearman']:.3f}, n={signal['n']})")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
