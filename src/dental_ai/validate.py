from __future__ import annotations

import argparse
from pathlib import Path

from .scientific_data import build_scientific_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize and validate the dental-composite dataset.")
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/original_dataset.csv"))
    parser.add_argument("--processed-csv", type=Path, default=Path("data/processed/normalized_dataset.csv"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/data_validation"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_scientific_dataset(args.raw_csv, args.processed_csv, args.report_dir)
    print("Dataset validation complete")
    print(f"Status: {summary['status']}")
    print(f"Rows: {summary['rows']}")
    print(f"Target available: {summary['target_available']}")
    print(f"Missing targets: {summary['missing_targets']}")
    print(f"Errors: {summary['errors']}")
    print(f"Warnings: {summary['warnings']}")
    print(f"Normalized dataset: {args.processed_csv}")
    print(f"Reports: {args.report_dir}")


if __name__ == "__main__":
    main()
