import math

from dental_ai.parse_measurements import parse_filler_percentage, parse_mean_sd


def test_parse_mean_sd_normal():
    mean, sd, status = parse_mean_sd("120.03 (11.66)")
    assert mean == 120.03
    assert sd == 11.66
    assert status == "mean_sd"


def test_parse_mean_sd_malformed_parenthesis():
    mean, sd, status = parse_mean_sd("96.77 (21.48")
    assert mean == 96.77
    assert sd == 21.48
    assert status == "mean_sd"


def test_parse_filler_wt_vol():
    wt, vol, status = parse_filler_percentage("77 wt%, 60 vol%")
    assert wt == 77
    assert vol == 60
    assert status == "wt+vol"


def test_parse_filler_percent_before_unit():
    wt, vol, status = parse_filler_percentage("84% wt%, NA")
    assert wt == 84
    assert math.isnan(vol)
    assert status == "wt"


def test_parse_filler_ambiguous_two_wt():
    wt, vol, status = parse_filler_percentage("87.0 wt%, 71.4 wt%")
    assert wt == 87.0
    assert math.isnan(vol)
    assert "multiple_wt_ambiguous" in status
