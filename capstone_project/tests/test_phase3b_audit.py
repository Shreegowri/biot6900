"""Synthetic failure cases. These tests contain no patient observations."""
import numpy as np
import pandas as pd
import pytest

from phase3b.spatial import fractions, TISSUE, BACKGROUND
from phase3b.crosscheck import reconcile, check_counts
from phase3b.linkage import counts_check
from phase3b.statistics import analyze, SCORES
from phase3b.fu import link
from phase3b.sources import verify
from phase3b.nuclei import inspect_counts


def test_compartment_rules():
    frame = pd.DataFrame(0, index=range(4), columns=sorted(TISSUE|BACKGROUND))
    frame["Tumor region"] = [30, 0, 0, 50]
    frame["High TIL stroma"] = [40, 0, 0, 0]
    frame["Stroma cell"] = [30, 0, 98, 49]
    frame["Hole (whitespace)"] = [100, 100, 0, 0]
    frame["Artefacts"] = [0, 0, 2, 1]
    d, status = fractions(frame)
    np.testing.assert_allclose(d.to_numpy(), [[.5,.3],[49/99,50/99]])
    assert status==dict(artefact_exclusions=1, no_tissue=1)
    with pytest.raises(ValueError):
        fractions(frame.drop(columns="Tumor"))


def test_same_roster_different_assignment():
    ids = pd.DataFrame({"id":["1","2"],"hasAnnot":[True,True]},index=["a","b"])
    qc = pd.DataFrame({"sample_id":["2","1"]},index=["a","b"])
    with pytest.raises(ValueError,match="conflict"):
        reconcile(ids,qc)
    assert len(reconcile(ids,qc.set_axis(["b","a"])))==2


def test_same_totals_different_section():
    s = pd.DataFrame(dict(section_id=["a","b"],spot_id=["a.1","b.1"],sample_id=["1","2"],
                          total=[550,650],genes_detected=[30,30]))
    r = pd.DataFrame(dict(sample_id=["1","2"],spots=1,UMIs=[650,550],median=30,min=30,max=30,
                          hasAnnot=True),index=["a","b"])
    with pytest.raises(AssertionError):
        check_counts(s,r)


def test_unavailable_control_preserves_signature():
    frame = pd.DataFrame(dict(sample_id="x",section_id="s",spot_id=list(map(str, range(20))),
                              stromal_fraction=[1]*10+[0]*10,tumor_fraction=[0]*10+[1]*10, depth=1300))
    for m in SCORES:
        frame[m] = np.arange(20)
    frame["epithelial_score"] = np.nan
    _, summary = analyze(frame)
    assert summary["metrics"]["nmf_score"]["n"]==1
    assert summary["metrics"]["epithelial_score"]["n"]==0
    frame.loc[0,"epithelial_score"]=1
    with pytest.raises(ValueError,match="Partial"):
        analyze(frame)


def test_exact_sample_alias_required():
    meta = pd.DataFrame(dict(sample=["X","Y"],CCG_ID=["a","b"]))
    nuclei = pd.DataFrame(dict(Sample_Short=["X","Y"],Sample=["b","a"]))
    with pytest.raises(ValueError, match="alias mismatch"):
        counts_check(meta,nuclei,None)


def test_matching_metadata_does_not_authorize_pairing():
    meta = pd.DataFrame([dict(sample="P01.T1", Patient="P01", baseline=True, Timepoint="Baseline",
        trial_number=1, arm_code="A", BluePrint="Basal", PAM50="Basal", BulkRNA_Profile="Y", n_caf=100)])
    candidate = pd.DataFrame([dict(candidate_bulk_id="b", trial_number=1, bulk_arm="Chemo->ICI",
                                   bulk_blueprint="Basal", bulk_pam50="Basal")])
    direct = pd.DataFrame([dict(Patient="P02", Timepoint="Baseline",bulk_id="other")])
    result = link(meta,candidate,direct,{"b":4},True)
    assert result.explicitly_baseline.item() and not result.eligible.item()


def test_changed_download_rejected(tmp_path):
    path = tmp_path/"study"
    path.write_bytes(b"old")
    with pytest.raises(ValueError):
        verify(path, {"bytes":3,"sha256":"0"*64})


def test_sparse_axis_rejects_repeated_gene():
    class Sparse(dict):
        attrs = {"encoding-type":"csr_matrix", "shape":(2,3)}
    matrix = Sparse(indptr=np.array([0,2,3]), indices=np.array([0,2,1]), data=np.array([3.,2.,1.]))
    obs = pd.DataFrame(dict(n_genes_by_counts=[2,1],n_genes=[2,1],total_counts=[5,1],n_counts=[5,1]))
    total, selected = inspect_counts(matrix,obs,np.array([2,1]),3)
    np.testing.assert_array_equal(total,[5,1])
    np.testing.assert_array_equal(selected,[[2,0],[0,1]])
    matrix["indices"][1]=0
    with pytest.raises(ValueError,match="Duplicated"):
        inspect_counts(matrix,obs,np.array([2,1]),3)
