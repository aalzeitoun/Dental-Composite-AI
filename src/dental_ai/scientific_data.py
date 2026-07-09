from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import schema as S
from .parse_measurements import parse_filler_percentage, parse_mean_sd
from .text_descriptors import add_all_text_descriptors

PARSER_VERSION = "0.1.0"


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    row: str | None = None
    column: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "row": self.row,
            "column": self.column,
        }


def make_record_ids(n_rows: int, prefix: str = "DC") -> list[str]:
    return [f"{prefix}{i:04d}" for i in range(1, n_rows + 1)]


def normalize_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the raw literature-extracted table into scientific columns.

    The function preserves the original raw text columns, adds stable record IDs,
    parses mean/SD measurement strings, parses filler percentage fields, and adds
    deterministic descriptor flags. It does not impute or drop rows.
    """
    missing = [col for col in S.REQUIRED_RAW_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required raw columns: {missing}")

    out = raw_df.copy()
    out.insert(0, S.RECORD_ID, make_record_ids(len(out)))
    out[S.ORIGINAL_SAMPLE_ID] = np.arange(len(out), dtype=int)

    measurement_specs = {
        S.RAW_FLEXURAL_STRENGTH: (
            S.FLEXURAL_STRENGTH_MEAN,
            S.FLEXURAL_STRENGTH_SD,
            S.FLEXURAL_STRENGTH_PARSE_STATUS,
        ),
        S.RAW_HARDNESS: (
            S.HARDNESS_MEAN,
            S.HARDNESS_SD,
            S.HARDNESS_PARSE_STATUS,
        ),
        S.RAW_ELASTIC_MODULUS: (
            S.ELASTIC_MODULUS_MEAN,
            S.ELASTIC_MODULUS_SD,
            S.ELASTIC_MODULUS_PARSE_STATUS,
        ),
    }
    for raw_col, (mean_col, sd_col, status_col) in measurement_specs.items():
        parsed = out[raw_col].apply(parse_mean_sd)
        out[mean_col] = parsed.apply(lambda item: item[0])
        out[sd_col] = parsed.apply(lambda item: item[1])
        out[status_col] = parsed.apply(lambda item: item[2])

    filler_parsed = out[S.RAW_FILLER_PERCENTAGE].apply(parse_filler_percentage)
    out[S.FILLER_WT_PCT] = filler_parsed.apply(lambda item: item[0])
    out[S.FILLER_VOL_PCT] = filler_parsed.apply(lambda item: item[1])
    out[S.FILLER_PCT_PARSE_STATUS] = filler_parsed.apply(lambda item: item[2])
    out[S.MISSING_FILLER_WT] = out[S.FILLER_WT_PCT].isna().astype(int)
    out[S.MISSING_FILLER_VOL] = out[S.FILLER_VOL_PCT].isna().astype(int)
    out[S.FILLER_PCT_WARNING] = out[S.FILLER_PCT_PARSE_STATUS].str.contains(
        "ambiguous|unparsed|numeric_no_unit", regex=True, na=True
    ).astype(int)

    out = add_all_text_descriptors(out)

    front_cols = [col for col in S.NORMALIZED_COLUMNS if col in out.columns]
    remaining_cols = [col for col in out.columns if col not in front_cols]
    return out[front_cols + remaining_cols]


def validate_normalized_dataset(df: pd.DataFrame) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for col in [S.RECORD_ID, S.ORIGINAL_SAMPLE_ID, S.TARGET_COLUMN]:
        if col not in df.columns:
            issues.append(ValidationIssue("error", "missing_column", f"Missing column: {col}", column=col))

    if S.RECORD_ID in df.columns and df[S.RECORD_ID].duplicated().any():
        duplicated = df.loc[df[S.RECORD_ID].duplicated(), S.RECORD_ID].astype(str).tolist()
        issues.append(ValidationIssue("error", "duplicate_record_id", f"Duplicate record IDs: {duplicated}"))

    if S.TARGET_COLUMN in df.columns:
        missing_target = df[df[S.TARGET_COLUMN].isna()]
        for _, row in missing_target.iterrows():
            issues.append(
                ValidationIssue(
                    "warning",
                    "missing_target",
                    "Flexural-strength target is missing; row will be excluded from supervised modeling.",
                    row=str(row.get(S.RECORD_ID)),
                    column=S.TARGET_COLUMN,
                )
            )

    for col in S.MEASUREMENT_MEAN_COLUMNS + S.MEASUREMENT_SD_COLUMNS:
        if col in df.columns:
            bad = df[df[col].notna() & (df[col] < 0)]
            for _, row in bad.iterrows():
                issues.append(
                    ValidationIssue("error", "negative_measurement", f"Negative value in {col}.", row=str(row.get(S.RECORD_ID)), column=col)
                )

    for col in S.PERCENTAGE_COLUMNS:
        if col in df.columns:
            bad = df[df[col].notna() & ((df[col] < 0) | (df[col] > 100))]
            for _, row in bad.iterrows():
                issues.append(
                    ValidationIssue("error", "percentage_out_of_range", f"Percentage outside 0-100 in {col}.", row=str(row.get(S.RECORD_ID)), column=col)
                )

    if S.FILLER_PCT_WARNING in df.columns:
        warned = df[df[S.FILLER_PCT_WARNING] == 1]
        for _, row in warned.iterrows():
            issues.append(
                ValidationIssue(
                    "warning",
                    "filler_parse_warning",
                    f"Filler percentage needs manual review: {row.get(S.FILLER_PCT_PARSE_STATUS)}.",
                    row=str(row.get(S.RECORD_ID)),
                    column=S.RAW_FILLER_PERCENTAGE,
                )
            )

    for status_col in [S.FLEXURAL_STRENGTH_PARSE_STATUS, S.HARDNESS_PARSE_STATUS, S.ELASTIC_MODULUS_PARSE_STATUS]:
        if status_col in df.columns:
            bad_status = df[df[status_col].isin(["unparsed"])]
            for _, row in bad_status.iterrows():
                issues.append(
                    ValidationIssue("error", "unparsed_measurement", f"Unparsed measurement status in {status_col}.", row=str(row.get(S.RECORD_ID)), column=status_col)
                )

    return issues


def summarize_validation(df: pd.DataFrame, issues: list[ValidationIssue]) -> dict[str, Any]:
    issue_counts = {
        "errors": sum(1 for issue in issues if issue.severity == "error"),
        "warnings": sum(1 for issue in issues if issue.severity == "warning"),
    }
    target_available = int(df[S.TARGET_COLUMN].notna().sum()) if S.TARGET_COLUMN in df else 0
    filler_warnings = int(df[S.FILLER_PCT_WARNING].sum()) if S.FILLER_PCT_WARNING in df else 0
    status = "PASS"
    if issue_counts["errors"]:
        status = "FAIL"
    elif issue_counts["warnings"]:
        status = "PASS WITH WARNINGS"

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "parser_version": PARSER_VERSION,
        "status": status,
        "rows": int(len(df)),
        "target_available": target_available,
        "missing_targets": int(len(df) - target_available),
        "filler_parse_warnings": filler_warnings,
        **issue_counts,
        "issues": [issue.as_dict() for issue in issues],
    }


def write_validation_reports(summary: dict[str, Any], output_dir: Path) -> None:
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Dataset Validation Report",
        "",
        f"Generated UTC: `{summary['generated_at_utc']}`",
        f"Parser version: `{summary['parser_version']}`",
        "",
        f"**Dataset status:** {summary['status']}",
        "",
        "## Summary",
        "",
        f"- Rows: {summary['rows']}",
        f"- Target available: {summary['target_available']}",
        f"- Missing targets: {summary['missing_targets']}",
        f"- Filler parse warnings: {summary['filler_parse_warnings']}",
        f"- Errors: {summary['errors']}",
        f"- Warnings: {summary['warnings']}",
        "",
        "## Issues requiring review",
        "",
    ]
    if summary["issues"]:
        lines.append("| Severity | Code | Row | Column | Message |")
        lines.append("|---|---|---|---|---|")
        for issue in summary["issues"]:
            lines.append(
                f"| {issue['severity']} | {issue['code']} | {issue.get('row') or ''} | {issue.get('column') or ''} | {issue['message']} |"
            )
    else:
        lines.append("No validation issues found.")
    lines.append("")
    (output_dir / "dataset_validation.md").write_text("\n".join(lines), encoding="utf-8")


def write_normalized_dataset(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def build_scientific_dataset(raw_csv: Path, processed_csv: Path, report_dir: Path) -> dict[str, Any]:
    raw_df = pd.read_csv(raw_csv)
    normalized = normalize_dataset(raw_df)
    issues = validate_normalized_dataset(normalized)
    summary = summarize_validation(normalized, issues)
    write_normalized_dataset(normalized, processed_csv)
    write_validation_reports(summary, report_dir)
    return summary
