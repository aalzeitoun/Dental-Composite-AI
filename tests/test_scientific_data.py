import pandas as pd

from dental_ai.scientific_data import make_record_ids, normalize_dataset, validate_normalized_dataset
from dental_ai import schema as S


def test_record_ids_are_stable_and_human_readable():
    assert make_record_ids(3) == ["DC0001", "DC0002", "DC0003"]


def test_normalize_dataset_creates_scientific_columns():
    df = pd.DataFrame(
        {
            S.RAW_COMPOSITE: ["A"],
            S.RAW_MANUFACTURER: ["Maker"],
            S.RAW_RESIN_MONOMER: ["Bis-GMA UDMA TEGDMA"],
            S.RAW_FILLER: ["silica zirconia nanofiller"],
            S.RAW_FILLER_PERCENTAGE: ["77 wt%, 60 vol%"],
            S.RAW_TYPE: ["Nanohybrid"],
            S.RAW_HARDNESS: ["67.1 (5.7)"],
            S.RAW_ELASTIC_MODULUS: ["10.7 (1.5)"],
            S.RAW_FLEXURAL_STRENGTH: ["120.03 (11.66)"],
        }
    )
    out = normalize_dataset(df)
    assert out.loc[0, S.RECORD_ID] == "DC0001"
    assert out.loc[0, S.FLEXURAL_STRENGTH_MEAN] == 120.03
    assert out.loc[0, S.FLEXURAL_STRENGTH_SD] == 11.66
    assert out.loc[0, S.HARDNESS_MEAN] == 67.1
    assert out.loc[0, S.ELASTIC_MODULUS_MEAN] == 10.7
    assert out.loc[0, S.FILLER_WT_PCT] == 77
    assert out.loc[0, S.FILLER_VOL_PCT] == 60


def test_validator_flags_missing_target_as_warning():
    df = pd.DataFrame(
        {
            S.RAW_COMPOSITE: ["A"],
            S.RAW_MANUFACTURER: ["Maker"],
            S.RAW_RESIN_MONOMER: ["Bis-GMA"],
            S.RAW_FILLER: ["silica"],
            S.RAW_FILLER_PERCENTAGE: ["77 wt%"],
            S.RAW_TYPE: ["Hybrid"],
            S.RAW_HARDNESS: ["67.1 (5.7)"],
            S.RAW_ELASTIC_MODULUS: ["10.7 (1.5)"],
            S.RAW_FLEXURAL_STRENGTH: [None],
        }
    )
    out = normalize_dataset(df)
    issues = validate_normalized_dataset(out)
    assert any(issue.code == "missing_target" and issue.severity == "warning" for issue in issues)
