"""Synthetic fixtures for GEO parsing and eligibility. No patient records are needed."""
import csv
import gzip

import pandas as pd
import pytest

from audit import hatzis as h


def source_header():
    # A field shifts rows in the second sample, as in the actual SuperSeries.
    return [
        ["!Series_geo_accession", h.PARENT],
        ["!Series_sample_id", "GSM1 GSM2"],
        ["!Series_relation", "SuperSeries of: GSE25055"],
        ["!Series_relation", "SuperSeries of: GSE25065"],
        ["!Sample_geo_accession", "GSM1", "GSM2"],
        ["!Sample_platform_id", "GPL96", "GPL96"],
        ["!Sample_taxid_ch1", "9606", "9606"],
        ["!Sample_data_processing", "MAS 5.0", "MAS 5.0"],
        ["!Sample_data_row_count", "1", "1"],
        ["!Sample_characteristics_ch1", "grade: 3", f"{h.RESPONSE}: RD"],
        ["!Sample_characteristics_ch1", f"{h.RESPONSE}: pCR", "type_taxane: Taxol"],
        ["!Sample_characteristics_ch1", "dlda30_prediction: RD", "dlda30_prediction: pCR"],
        ["!series_matrix_table_begin"],
    ]


def test_characteristics_follow_each_gsm_and_key():
    meta = h.parse_samples(source_header(), h.PARENT)
    assert meta[h.RESPONSE].to_dict() == {"GSM1": "pCR", "GSM2": "RD"}
    assert meta.type_taxane.tolist() == ["", "Taxol"]
    assert meta.grade.tolist() == ["3", ""]


def test_repeat_characteristic_rejected():
    rows = source_header()
    rows.insert(-1, ["!Sample_characteristics_ch1", "", f"{h.RESPONSE}: RD"])
    with pytest.raises(ValueError, match="Duplicate"):
        h.parse_samples(rows, h.PARENT)


@pytest.mark.parametrize("problem,expected", [
    ("header", "Expression header"), ("nonfinite", "non-finite"),
    ("truncated", "Truncated"), ("width", "Bad matrix row")
])
def test_corrupt_matrix_rejected(problem, expected, monkeypatch, tmp_path):
    monkeypatch.setattr(h, "PROBES", 1)
    path = tmp_path / "synthetic.gz"
    header = ["GSM2", "GSM1"] if problem == "header" else ["GSM1", "GSM2"]
    values = ["P1", "1", "nan" if problem == "nonfinite" else "3"]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(source_header())
        writer.writerow(["ID_REF"] + header)
        writer.writerow(values[:-1] if problem == "width" else values)
        if problem != "truncated":
            writer.writerow(["!series_matrix_table_end"])
    with pytest.raises(ValueError, match=expected):
        h.read_series(path, h.PARENT)


def test_subseries_membership_values_and_annotations():
    meta = pd.DataFrame({"sample id": ["s1", "s2"]}, index=["GSM1", "GSM2"])
    mat = pd.DataFrame({"GSM1": [1., 2.], "GSM2": [3., 4.]}, index=["a", "b"])
    parent = meta, mat
    child = meta.iloc[[1]].copy(), mat.loc[["b", "a"], ["GSM2"]].copy()
    h.verify_child(parent, child, {"GSM1"})
    with pytest.raises(ValueError, match="overlap"):
        h.verify_child(parent, child, {"GSM2"})
    with pytest.raises(ValueError, match="Discrepant"):
        h.verify_child(parent, (child[0], child[1] + 1), set())
    child[0].iloc[0, 0] = "s1"
    with pytest.raises(ValueError, match="annotations disagree"):
        h.verify_child(parent, child, set())


def test_observed_response_only_and_receptor_logic():
    data = pd.DataFrame({
        h.RESPONSE: ["NA", "RD", "pCR", "RD", "RD", "pCR", "RD"],
        "dlda30_prediction": ["pCR"] * 7,
        "pathologic_response_rcb_class": ["RCB-0/I"] * 7,
        "er_status_ihc": ["N", "N", "P", "I", "N", "NA", "P"],
        "pr_status_ihc": ["N", "N", "I", "N", "P", "P", "N"],
        "her2_status": ["N", "N", "N", "N", "I", "N", "P"],
        "subseries": [h.DISCOVERY] * 5 + [h.VALIDATION] * 2,
    })
    result = h.clinical_flags(data)
    assert pd.isna(result.pcr.iloc[0])
    assert result.pcr.iloc[1] == 0
    assert result.hr.tolist() == ["N", "N", "P", "unknown", "P", "P", "P"]
    assert result.preop_replication.tolist() == [False, True, True, False, False, False, False]
    assert result.index[result.mixed_timing_sensitivity].tolist() == [5]
    data.loc[0, h.RESPONSE] = "not recorded"
    with pytest.raises(ValueError, match="Unexpected pCR"):
        h.clinical_flags(data)


def test_multi_gene_control_missing_and_multi_probe_mapping():
    source = pd.DataFrame({
        "ID": ["p1", "p2_x_at", "p3", "p4", "AFFX-A", "p6"],
        "Gene symbol": ["X", "X", "X///Y", "X", "ACTB", ""],
        "Gene ID": ["1", "1", "1///2", "1///2", "60", ""],
        "Platform_SPOTID": ["", "", "", "", "--Control", ""],
    })
    probes, genes = h.probe_mapping(source)
    assert probes.status.tolist() == ["direct", "direct", "multiple_genes",
                                      "multiple_genes", "control", "unmapped"]
    assert genes.symbol.tolist() == ["X", "X"]
    assert genes.probe_sets_per_gene.tolist() == [2, 2]
    assert genes.x_probe.tolist() == [False, True]
    source.loc[1, "Gene ID"] = "2"
    with pytest.raises(ValueError, match="Conflicting"):
        h.probe_mapping(source)
