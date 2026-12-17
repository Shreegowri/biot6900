"""Synthetic controls for regional support and paired signal aggregation."""
import numpy as np
import pandas as pd
import pytest

from phase3b.spatial import TISSUE
from phase7.spatial import arms, aggregate, mapping


def test_anatomy_regions_ignore_ties_and_require_direct_evidence():
    x = pd.DataFrame(dict(stromal_fraction=[.5, .6, 0, .5], tumor_fraction=[.5, .4, .8, 0]))
    h = pd.DataFrame(0, index=x.index, columns=sorted(TISSUE))
    h["High TIL stroma"] = [5, 6, 0, 0]
    h["Low TIL stroma"] = [5, 3, 6, 0]
    h["Vessels"] = [0, 1, 0, 0]
    h["Tumor"] = [0, 0, 4, 10]
    result = arms(x, h)
    for a, b in result.values():
        assert not (a & b).any()
    assert result["high_minus_low_TIL"][0].tolist() == [False, True, False, False]
    assert result["high_minus_low_TIL"][1].tolist() == [False, False, True, False]
    assert result["stroma_minus_tumor"][0].tolist() == [False, True, False, True]
    assert result["tumor_minus_stroma"][0].tolist() == [False, False, True, False]
    assert result["vessel_minus_none"][0].tolist() == [False, True, False, False]


def test_specimen_level_complete_panel_and_eligibility():
    index = np.arange(60)*2
    data = pd.DataFrame(dict(sample_id=np.repeat(["a", "b", "c"], 20), depth=10000),
                        index=index)
    mask = pd.Series(np.tile(([True]*10 + [False]*10), 3), index=index)
    mask.iloc[-1] = True  # One side has only nine spots.
    sides = dict(stroma_minus_tumor=(mask, ~mask))
    counts = pd.DataFrame({"g": mask.astype(int), "h": 3*mask.astype(int)})
    counts.loc[data.sample_id == "b", "g"] = -1  # Missing gene must never become zero.
    support = counts.ge(0).groupby(data.sample_id).all()
    summary = aggregate(data, sides, counts, support, {"id_caf": ["g", "h"],
                                                      "nmf_caf_1": ["g", "unknown"]})
    x, y = summary.iloc[0], summary.iloc[1]
    assert x.panel_complete == x.region_supported == 2 and x.eligible == 1
    assert x.positive == 1 and x["median"] == pytest.approx((np.log(2) + np.log(4))/2)
    assert y.eligible == 0 and y.status == "missing_genes" and pd.isna(y["median"])


def test_no_rescue_of_ambiguous_mapping():
    genes = pd.DataFrame(dict(symbol=["old", "x", "z"], reference_symbol=["new", "x", "z"],
                              one_to_one=[True, False, True], hgnc_id=["A", "B", "C"],
                              mapping=["previous_symbol", "approved_symbol", "ambiguous_symbol"]))
    assert mapping({"new", "x", "z"}, genes) == {"new": "old"}
