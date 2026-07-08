from __future__ import annotations

import pandas as pd

from .text_descriptors import add_all_text_descriptors


def add_conservative_text_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for the richer deterministic descriptor layer."""
    return add_all_text_descriptors(df)
