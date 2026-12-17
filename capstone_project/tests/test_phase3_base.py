"""Synthetic guards for score transfer, alignment and complete-case policy."""
from io import BytesIO
import numpy as np
import pandas as pd
import pytest

from phase3.base import compute, stream_counts
from phase3.trial import select, require_partition


def test_score_excludes_targets_even_from_depth():
    x=pd.DataFrame({"FAP":[0,17],"LRRC15":[5,0],"A":[3,3],"B":[2,2]})
    w={"learned":pd.Series({"B":.3,"A":.7})}
    out=compute(x,[15,27],w)
    np.testing.assert_array_equal(out.depth,[10,10])
    np.testing.assert_allclose(out.learned,.7*np.log1p(3000)+.3*np.log1p(2000))
    np.testing.assert_allclose(out.LRRC15,[np.log1p(5000),0])
    with pytest.raises(ValueError):
        compute(x,[15,27],{"bad":pd.Series({"FAP":1.0})})
    with pytest.raises(ValueError):
        compute(x,[5,17],w)


def test_fractional_bulk_keeps_precision():
    x=pd.DataFrame({"FAP":[0.25],"LRRC15":[1.5],"A":[.5]})
    out=compute(x,[3.75],{"one":pd.Series({"A":1.})})
    assert out.one.iloc[0]==pytest.approx(np.log1p(2500))


def test_sparse_reordering_and_repeated_coordinates():
    head=b"%%MatrixMarket matrix coordinate integer general\n% example\n3 2 3\n"
    body=b"1 1 23\n3 1 12\n1 2 7\n"
    v,t,n=stream_counts(BytesIO(head+body),3,2,[2,0],chunk_size=4)
    np.testing.assert_array_equal(v,[[12,23],[0,7]])
    np.testing.assert_array_equal(t,[35,7])
    np.testing.assert_array_equal(n,[2,1])
    with pytest.raises(ValueError):
        stream_counts(BytesIO(head+body.replace(b"3 1",b"1 1")),3,2,[1])
    with pytest.raises(ValueError):
        stream_counts(BytesIO(head+body),3,2,[-1])


def test_trial_exclusion_follows_profile_ids_and_is_joint():
    rows=pd.DataFrame({"patient_id":["01","02","03"],"profile_id":["B","C","A"],"gsm":["1","2","3"]})
    x=pd.DataFrame({"m2":[np.nan,12,15],"m3":[10,22,np.nan]},index=["A","B","C"])
    retained,assay=select(rows,x,["m2","m3"])
    assert retained.patient_id.tolist()==["01"] and assay.index.tolist()==["01"]
    assert assay.loc["01","m3"]==22
    with pytest.raises(ValueError):
        select(rows.assign(patient_id=["01","01","03"]),x,["m2","m3"])
    with pytest.raises(ValueError):
        select(rows,x.rename(index={"B":"D"}),["m2","m3"])


def test_partition_must_cover_only_eligible_patients():
    require_partition(["01","02"],["03"],["01","02","03"])
    for train,test in [(["01","03"],["03"]),(["01"],["02"]),(["01","02","04"],["03"])]:
        with pytest.raises(ValueError):
            require_partition(train,test,["01","02","03"])
