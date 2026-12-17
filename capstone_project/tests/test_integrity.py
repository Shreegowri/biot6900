"""Example-based guards. All small records in this module are synthetic."""
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from audit import atlas, crosswalk, fetch


def test_pal_grouping_does_not_change_other_studies():
    x, y = sorted(atlas.PAIRED)
    assert atlas.patient_key(atlas.PAL, x) == atlas.patient_key(atlas.PAL, y)
    assert atlas.patient_key("elsewhere", x) != atlas.patient_key("elsewhere", y)
    assert atlas.patient_key("A", "007") != atlas.patient_key("A", "7")


def test_canonical_sparse_hashes_and_integrity(tmp_path):
    with h5py.File(tmp_path/"test.h5", "w") as f:
        group = f.create_group("counts")
        group.attrs.update({"encoding-type":"csr_matrix","shape":(2,4)})
        group["indptr"] = [0,2,4]
        group["indices"] = [3,1,1,3]
        group["data"] = [1.,2.,2.,1.]
        hashes, totals, hits, by_gene = atlas.count_audit(group, (2,4), block=1)
        assert hashes[0] == hashes[1]
        np.testing.assert_array_equal(totals, [3,3])
        np.testing.assert_array_equal(hits, [2,2])
        np.testing.assert_array_equal(by_gene, [0,2,0,2])
        group["indices"][0] = 1
        with pytest.raises(ValueError, match="Duplicate"):
            atlas.count_audit(group, (2,4))
        for bad in [np.nan, -5., 0.25, np.inf]:
            group["data"][0] = bad
            with pytest.raises(ValueError, match="Non-integer"):
                atlas.count_audit(group, (2,4))


def test_wu_only_links_full_ids():
    a = pd.DataFrame({"batch":[atlas.WU]*2,"atlas_id":["wu_natgen__A_XX","wu_natgen__B_XX"],
                      "donor_id":["wu_natgen_A","wu_natgen_B"]})
    b = pd.DataFrame({"sample_id":["B","A","A"],"cell_id":["B_XX","A_XX","A_YY"]})
    links = crosswalk.wu_intersection(a,b)
    assert len(links) == 3 and (links["_merge"]=="both").sum()==2
    with pytest.raises(pd.errors.MergeError):
        crosswalk.wu_intersection(a,pd.concat([b,b]))
    with pytest.raises(ValueError, match="prefix"):
        crosswalk.wu_intersection(a,b.assign(sample_id=["A","B","A"]))


def test_gene_ambiguity_and_stable_id_mismatch():
    df = pd.DataFrame(dict(symbol=["ABC","XYZ"], hgnc_id=["H1","H2"],
           prev_symbol=["OLD|BAD","BAD"],entrez_id=["1","2"],
           ensembl_gene_id=["ENSG01","ENSG02"],status=["Approved"]*2))
    table = crosswalk.gene_lookup(df)
    assert crosswalk.resolve(table,"BAD")[0] == ""
    assert crosswalk.resolve(table,"OLD") == ("H1","previous_symbol")
    assert crosswalk.resolve(table,"ABC","entrez_id","2")[0] == ""
    assert crosswalk.resolve(table,"XYZ","ensembl_gene_id","ENSG02")[0] == "H2"
    assert crosswalk.resolve(table,"abc")[0] == ""


def test_changed_source_stops_run(tmp_path):
    p = tmp_path/"input"
    src = {"url":"https://example.com/test", "bytes":3}
    p.write_bytes(b"abc")
    stamp = fetch.fingerprint(p, src)
    assert stamp["sha256"] == hashlib.sha256(b"abc").hexdigest()
    p.write_bytes(b"bad")
    with pytest.raises(ValueError,match="mismatch"):
        fetch.check(p,src,stamp)
    with pytest.raises(ValueError,match="mismatch"):
        fetch.fingerprint(p,dict(src,bytes=4))


def test_no_escape_or_implicit_repeated_destination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/"sources").mkdir()
    path = tmp_path/"sources/atlas.json"
    rec = {"file":"atlas/../outside","url":"https://example.com"}
    path.write_text(json.dumps([rec]))
    with pytest.raises(ValueError, match="Unsafe"):
        fetch.manifest(["atlas"])
    path.write_text(json.dumps([dict(rec,file="atlas/a")]*2))
    with pytest.raises(ValueError, match="Duplicate"):
        fetch.manifest(["atlas"])
