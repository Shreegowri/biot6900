"""Synthetic tests for complete-profile counting, pairing and QC integrity."""
import numpy as np
import pandas as pd
import pytest

from phase2.bridge import complete_intersection, summarize_pairs
from phase2.select import align


def test_joint_missingness_must_follow_patient_columns():
    names = ["proliferation","immune","general_fibroblast","fixed_marker","nmf_candidate"]
    availability = pd.DataFrame(dict(panel=names,source_symbol=list("ABCDE")))
    obs = {k:np.ones(4,dtype=bool) for k in "ABCDE"}
    obs["A"][0] = obs["D"][0] = obs["E"][1] = False
    result = complete_intersection(availability,obs)
    assert result["M2_candidates"]["complete_profiles"]==3
    assert result["M3_fixed"]["complete_profiles"]==3
    assert result["M3_nmf"]["complete_profiles"]==2
    availability.loc[4,"source_symbol"]=""
    assert complete_intersection(availability,obs)["M3_nmf"] is None


def test_specificity_requires_both_compartments_in_same_donor():
    frame = pd.DataFrame(dict(patient_id=["A","A","B","C"],annotation=["CAF","Mural","CAF","Mural"],
                              marker=[2,1,7,12]))
    stats = summarize_pairs(frame,"marker",minimum=1)
    mural = next(x for x in stats if x["contrast"]=="CAF vs Mural")
    assert mural["patients"]==1 and mural["p50"]==1
    assert all(x["patients"]==0 for x in summarize_pairs(frame,"marker",minimum=2))


def test_reject_misassigned_cell_or_unsupported_qc_selection():
    qc = pd.DataFrame(dict(patient_id=["p1","p2"],batch="b",donor_id=["d1","d2"],
                           author_cell_type="CAF",qc_pass=True,selected_caf=True,is_caf=True,
                           supported_caf=True,ambiguous_specimen=False,extra_myofibroblast=False,
                           competing_lineage=False),index=["b01","b02"])
    assert align(qc,qc.iloc[::-1]).equals(qc)
    with pytest.raises(ValueError):
        align(qc,qc.assign(donor_id="d2"))
    with pytest.raises(ValueError):
        align(qc,qc.assign(qc_pass=False))
    with pytest.raises(ValueError):
        align(qc,qc.iloc[[0,0]])
