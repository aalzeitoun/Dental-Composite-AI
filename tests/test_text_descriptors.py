import numpy as np
import pandas as pd

from dental_ai.text_descriptors import add_all_text_descriptors


def test_monomer_descriptors_handle_common_variants():
    df = pd.DataFrame({
        "Resin Monomer": ["BisGMA, EBPADMA, TEGDMA", "UDMA and EBPDMA", None],
        "Filler": ["", "", ""],
        "Type": ["", "", ""],
    })
    out = add_all_text_descriptors(df)
    assert out.loc[0, "monomer_has_bis_gma"] == 1
    assert out.loc[0, "monomer_has_ebpdma_ebpadma"] == 1
    assert out.loc[0, "monomer_has_tegdma"] == 1
    assert out.loc[1, "monomer_has_udma"] == 1
    assert out.loc[2, "monomer_known"] == 0


def test_filler_descriptors_detect_chemistry_and_morphology():
    df = pd.DataFrame({
        "Resin Monomer": [""],
        "Filler": ["Barium aluminium fluoride glass / zirconia-silica nanocluster"],
        "Type": ["Flowable nano-filled"],
    })
    out = add_all_text_descriptors(df)
    assert out.loc[0, "filler_has_barium_ba"] == 1
    assert out.loc[0, "filler_has_aluminum_alumina_al"] == 1
    assert out.loc[0, "filler_has_fluoride_f"] == 1
    assert out.loc[0, "filler_has_zirconia_zr"] == 1
    assert out.loc[0, "morph_has_nano"] == 1
    assert out.loc[0, "morph_is_flowable"] == 1


def test_particle_size_parser_extracts_nm_and_micrometer_ranges():
    df = pd.DataFrame({
        "Resin Monomer": [""],
        "Filler": ["0.6-10m zirconia/silica clusters, 20nm silica and zirconia (4-11nm)"],
        "Type": ["nano-hybrid"],
    })
    out = add_all_text_descriptors(df)
    assert out.loc[0, "particle_size_known"] == 1
    assert np.isclose(out.loc[0, "particle_size_min_nm"], 4.0)
    assert np.isclose(out.loc[0, "particle_size_max_nm"], 10000.0)
