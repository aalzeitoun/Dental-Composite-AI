from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def _norm(text: object) -> str:
    if pd.isna(text):
        return ""
    s = str(text).lower()
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _contains(text: object, pattern: str) -> int:
    return int(re.search(pattern, _norm(text), flags=re.IGNORECASE) is not None)


def _count_flags(row: pd.Series, cols: Iterable[str]) -> int:
    return int(sum(int(row.get(c, 0)) for c in cols))


def add_monomer_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    """Add low-dimensional deterministic monomer descriptors.

    The goal is not to tokenize every string. It is to extract a small, auditable
    set of chemistry-aware flags suitable for the current small-data regime.
    """
    out = df.copy()
    monomer = out.get("Resin Monomer", pd.Series(index=out.index, dtype=object))

    specs = {
        "monomer_has_bis_gma": r"\bbis\s*-?\s*gma\b|\bbisgma\b",
        "monomer_has_bis_ema": r"\bbis\s*-?\s*ema\b|\bbisema\b",
        "monomer_has_udma": r"\budma\b",
        "monomer_has_tegdma": r"\btegdma\b",
        "monomer_has_ebpdma_ebpadma": r"\bebp[ad]?dma\b",
        "monomer_has_pmma": r"\bpmma\b|polymethyl",
        "monomer_has_silorane_epoxy": r"silorane|epoxy",
        "monomer_has_methacrylate_silane": r"methacrylate|silyl|silane",
    }
    for col, pat in specs.items():
        out[col] = monomer.apply(lambda x, p=pat: _contains(x, p))

    monomer_cols = list(specs)
    out["monomer_known"] = monomer.apply(lambda x: int(bool(_norm(x))))
    out["monomer_descriptor_count"] = out.apply(lambda r: _count_flags(r, monomer_cols), axis=1)
    out["monomer_has_diluent"] = out[["monomer_has_tegdma", "monomer_has_ebpdma_ebpadma"]].max(axis=1)
    out["monomer_has_base_resin"] = out[["monomer_has_bis_gma", "monomer_has_bis_ema", "monomer_has_udma"]].max(axis=1)
    return out


def add_filler_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic filler-chemistry and morphology descriptors."""
    out = df.copy()
    filler = out.get("Filler", pd.Series(index=out.index, dtype=object))
    typ = out.get("Type", pd.Series(index=out.index, dtype=object))
    combined = filler.fillna("").astype(str) + " " + typ.fillna("").astype(str)

    filler_specs = {
        "filler_has_silica_sio2": r"silica|sio\s*2|\bsi\b",
        "filler_has_zirconia_zr": r"zircon|\bzr\b",
        "filler_has_barium_ba": r"barium|\bba\b",
        "filler_has_aluminum_alumina_al": r"alumina|aluminium|aluminum|\bal\b",
        "filler_has_boron_b": r"borosilicate|\bb\b",
        "filler_has_fluoride_f": r"fluoride|fluoro|\bf\b",
        "filler_has_ytterbium_yb": r"ytterbium|\byb\b",
        "filler_has_quartz": r"quartz",
        "filler_has_glass": r"glass|ceramic",
        "filler_has_fiber": r"fiber|fibre|e-glass",
        "filler_has_titanium_tio2": r"tio\s*2|titanium|\bti\b",
        "filler_has_zinc_zno": r"zno|zinc|\bzn\b",
    }
    for col, pat in filler_specs.items():
        out[col] = filler.apply(lambda x, p=pat: _contains(x, p))

    morphology_specs = {
        "morph_has_nano": r"nano|\bnm\b",
        "morph_has_micro": r"micro|\bµm\b|\bum\b|\bm\)",
        "morph_has_hybrid": r"hybrid",
        "morph_has_cluster": r"cluster",
        "morph_has_prepolymer": r"pre[-\s]?polymer",
        "morph_is_flowable": r"flow",
        "morph_is_bulk_fill": r"bulk",
    }
    for col, pat in morphology_specs.items():
        out[col] = combined.apply(lambda x, p=pat: _contains(x, p))

    filler_cols = list(filler_specs)
    out["filler_known"] = filler.apply(lambda x: int(bool(_norm(x))))
    out["filler_chemistry_count"] = out.apply(lambda r: _count_flags(r, filler_cols), axis=1)
    out["filler_is_radiopaque_chemistry"] = out[
        ["filler_has_barium_ba", "filler_has_zirconia_zr", "filler_has_ytterbium_yb"]
    ].max(axis=1)
    return out


_SIZE_TOKEN = re.compile(r"(?P<a>\d+(?:\.\d+)?)\s*(?:[-/]\s*(?P<b>\d+(?:\.\d+)?))?\s*(?P<unit>nm|µm|um|m)\b", re.I)


def _particle_sizes_nm(text: object) -> tuple[float, float, int]:
    """Extract approximate particle-size min/max in nm.

    In the source table, some micrometer symbols appear as plain 'm'. Because a
    dental filler particle written as '5m' is very likely 5 micrometers, this
    parser treats standalone m as micrometers and flags that a size was found.
    """
    s = _norm(text)
    values: list[float] = []
    for m in _SIZE_TOKEN.finditer(s):
        unit = m.group("unit").lower()
        factor = 1.0 if unit == "nm" else 1000.0
        values.append(float(m.group("a")) * factor)
        if m.group("b"):
            values.append(float(m.group("b")) * factor)
    if not values:
        return np.nan, np.nan, 0
    return float(min(values)), float(max(values)), 1


def add_particle_size_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    filler = out.get("Filler", pd.Series(index=out.index, dtype=object))
    parsed = filler.apply(_particle_sizes_nm)
    out["particle_size_min_nm"] = parsed.apply(lambda x: x[0])
    out["particle_size_max_nm"] = parsed.apply(lambda x: x[1])
    out["particle_size_known"] = parsed.apply(lambda x: x[2])
    return out


def add_all_text_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    out = add_monomer_descriptors(df)
    out = add_filler_descriptors(out)
    out = add_particle_size_descriptors(out)
    return out
