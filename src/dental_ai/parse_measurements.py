from __future__ import annotations

import re
from typing import Optional, Tuple

import numpy as np
import pandas as pd

_NUMBER = r"[-+]?\d*\.?\d+"


def parse_mean_sd(value: object) -> Tuple[float, float, str]:
    """Parse strings like '120.03 (11.66)' into mean, sd, parse_status.

    The parser is intentionally conservative. It extracts the first number as the
    mean and the first parenthesized number as the standard deviation when present.
    It also handles malformed strings such as '96.77 (21.48'.
    """
    if pd.isna(value):
        return np.nan, np.nan, "missing"

    text = str(value).strip()
    nums = re.findall(_NUMBER, text)
    if not nums:
        return np.nan, np.nan, "unparsed"

    mean = float(nums[0])
    sd = np.nan
    status = "mean_only"

    paren_match = re.search(r"\(([-+]?\d*\.?\d+)", text)
    if paren_match:
        sd = float(paren_match.group(1))
        status = "mean_sd"
    elif len(nums) >= 2:
        sd = float(nums[1])
        status = "mean_sd_no_parentheses"

    return mean, sd, status


def parse_filler_percentage(value: object) -> Tuple[float, float, str]:
    """Parse filler wt% and vol% values from semi-structured text.

    Returns: filler_wt_pct, filler_vol_pct, parse_status.
    Ambiguous values are preserved with status flags rather than forced into a
    possibly false conversion.
    """
    if pd.isna(value):
        return np.nan, np.nan, "missing"

    text = str(value).strip().lower()
    if not text or text in {"na", "nan", "none"}:
        return np.nan, np.nan, "missing"

    # Accept both '77 wt%' and '84% wt'.
    wt_matches = re.findall(rf"({_NUMBER})\s*%?\s*wt", text)
    vol_matches = re.findall(rf"({_NUMBER})\s*%?\s*vol", text)

    wt = float(wt_matches[0]) if wt_matches else np.nan
    vol = float(vol_matches[0]) if vol_matches else np.nan

    status_parts = []
    if not np.isnan(wt):
        status_parts.append("wt")
    if not np.isnan(vol):
        status_parts.append("vol")

    # If there are two wt values and no vol value, preserve ambiguity.
    if len(wt_matches) > 1 and not vol_matches:
        status_parts.append("multiple_wt_ambiguous")

    # If there are percentages but no recognized unit, flag it.
    all_numbers = re.findall(_NUMBER, text)
    if not status_parts and all_numbers:
        status_parts.append("numeric_no_unit")

    if not status_parts:
        status_parts.append("unparsed")

    return wt, vol, "+".join(status_parts)


def add_parsed_measurement_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with parsed measurement and filler-percentage columns."""
    out = df.copy()

    measurement_specs = {
        "Flexure strength Mpa": "flexural_strength",
        "Hardness N/mm2": "hardness",
        "modulus of elasticity E [GPa]": "elastic_modulus",
    }
    for raw_col, prefix in measurement_specs.items():
        if raw_col not in out.columns:
            continue
        parsed = out[raw_col].apply(parse_mean_sd)
        out[f"{prefix}_mean"] = parsed.apply(lambda x: x[0])
        out[f"{prefix}_sd"] = parsed.apply(lambda x: x[1])
        out[f"{prefix}_parse_status"] = parsed.apply(lambda x: x[2])

    if "Filler percentage" in out.columns:
        parsed_filler = out["Filler percentage"].apply(parse_filler_percentage)
        out["filler_wt_pct"] = parsed_filler.apply(lambda x: x[0])
        out["filler_vol_pct"] = parsed_filler.apply(lambda x: x[1])
        out["filler_pct_parse_status"] = parsed_filler.apply(lambda x: x[2])
        out["missing_filler_wt"] = out["filler_wt_pct"].isna().astype(int)
        out["missing_filler_vol"] = out["filler_vol_pct"].isna().astype(int)

    out["original_sample_id"] = np.arange(len(out), dtype=int)
    return out
