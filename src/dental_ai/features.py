from __future__ import annotations

import re

import pandas as pd


def _contains(text: object, pattern: str) -> int:
    if pd.isna(text):
        return 0
    return int(re.search(pattern, str(text), flags=re.IGNORECASE) is not None)


def add_conservative_text_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add low-dimensional, deterministic composition flags.

    These features are intentionally conservative to avoid p >> n feature
    explosion on the current tiny dataset.
    """
    out = df.copy()
    monomer = out.get("Resin Monomer", pd.Series(index=out.index, dtype=object))
    filler = out.get("Filler", pd.Series(index=out.index, dtype=object))
    typ = out.get("Type", pd.Series(index=out.index, dtype=object))

    out["has_bis_gma"] = monomer.apply(lambda x: _contains(x, r"bis[-\s]?gma"))
    out["has_bis_ema"] = monomer.apply(lambda x: _contains(x, r"bis[-\s]?ema"))
    out["has_udma"] = monomer.apply(lambda x: _contains(x, r"\budma\b"))
    out["has_tegdma"] = monomer.apply(lambda x: _contains(x, r"\btegdma\b"))
    out["has_pmma"] = monomer.apply(lambda x: _contains(x, r"\bpmma\b|polymethyl"))
    out["has_epoxy_silorane"] = monomer.apply(lambda x: _contains(x, r"epoxy|silorane"))

    out["has_silica"] = filler.apply(lambda x: _contains(x, r"silica|si"))
    out["has_zirconia"] = filler.apply(lambda x: _contains(x, r"zircon"))
    out["has_barium"] = filler.apply(lambda x: _contains(x, r"barium|\bba\b"))
    out["has_quartz"] = filler.apply(lambda x: _contains(x, r"quartz"))
    out["has_fiber"] = filler.apply(lambda x: _contains(x, r"fiber|fibre"))
    out["has_nanofiller_text"] = filler.apply(lambda x: _contains(x, r"nano"))

    out["is_flowable"] = typ.apply(lambda x: _contains(x, r"flow"))
    out["is_microhybrid"] = typ.apply(lambda x: _contains(x, r"micro[-\s]?hybrid"))
    out["is_nanohybrid_or_nanofilled"] = typ.apply(lambda x: _contains(x, r"nano"))
    out["is_bulk_fill"] = typ.apply(lambda x: _contains(x, r"bulk"))

    return out
