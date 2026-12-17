"""Synthetic fixtures for identity, endpoint and matrix safeguards, never findings."""
import gzip

import pandas as pd
import pytest

from audit.ispy import annotate, clinical_check, read_matrix, select_primary


def fixture():
    # A deliberately synthetic pair using the only allowed duplicate identifier.
    frame = pd.DataFrame({
        "profile_id": ["629606-GPL16233", "629606-GPL20078", "002222"],
        "patient_id": ["629606", "629606", "002222"],
        "platform": ["GPL30493", "GPL20078", "GPL30493"],
        "gsm": ["GSM1", "GSM2", "GSM3"], "regimen": ["Paclitaxel + Ganitumab"] * 2 + ["Paclitaxel"],
        "hr": ["0", "0", "1"], "her2": ["0", "0", "0"],
        "mp": ["0", "0", "1"], "pcr": ["1", "1", "0"],
    })
    return annotate(frame)


def test_duplicate_patient_is_one_unit_regardless_of_input_order():
    for data in (fixture(), fixture().iloc[::-1]):
        marked = select_primary(data)
        assert len(marked) == 3
        assert set(marked[marked.primary].profile_id) == {"629606-GPL20078", "002222"}
        assert marked[marked.primary].pcr.sum() == 1


@pytest.mark.parametrize(("key", "value", "message"), [
    ("pcr", 0, "Discordant"), ("patient_id", "002222", "Unreviewed"),
    ("profile_id", "002222", "Duplicate profile_id"), ("gsm", "GSM3", "Duplicate gsm"),
])
def test_unexplained_repeats_fail(key, value, message):
    data = fixture()
    data.at[0, key] = value
    with pytest.raises(ValueError, match=message):
        select_primary(data)


@pytest.mark.parametrize(("column", "bad"), [
    ("regimen", "Paclitaxel?"), ("regimen", "Paclitaxel + Trastuzumab"),
    ("pcr", ""), ("pcr", "NA"), ("mp", "2"), ("patient_id", "12"),
])
def test_label_checks(column, bad):
    data = fixture().astype(str)
    data.at[0, column] = bad
    with pytest.raises(ValueError):
        annotate(data)


def test_tcia_disagreements_and_one_sided_ids():
    geo = select_primary(fixture()).query("primary")
    tcia = pd.DataFrame({
        "Patient_ID": ["629606", "555555"], "HR": ["0", "1"], "HER2": ["0", "0"],
        "MP": ["0", "1"], "pCR": ["1", "0"], "Arm": ["Paclitaxel + Ganitumab", "Paclitaxel"],
        "Age_at_Screening": ["42", "51"], "Race": ["NA", "White"],
        "ethnicity": ["", "NA"], "menopausal_status": ["", ""],
    })
    result, audit = clinical_check(geo, tcia)
    assert set(result.patient_id) == {"629606", "002222"}
    assert set(audit.source) == {"both", "geo_only", "tcia_only"}
    assert result.race.isna().all()
    assert result.loc[result.patient_id.eq("002222"), "age"].isna().all()
    with pytest.raises(pd.errors.MergeError):
        clinical_check(geo, pd.concat([tcia, tcia]))
    tcia.at[0, "pCR"] = "0"
    with pytest.raises(ValueError, match="Conflicting pcr"):
        clinical_check(geo, tcia)


HEADER = "002222\t629606-GPL20078\t629606-GPL16233\n"
ROWS = "X\t1\t2\tNA\nY\t3\tNA\t4\n"


def test_matrix_reordered_by_labels_and_only_explicit_na_is_missing(tmp_path):
    path = tmp_path / "example.gz"
    path.write_bytes(gzip.compress((HEADER + ROWS).encode()))
    ordered, genes = read_matrix(path, select_primary(fixture()))
    assert ordered.profile_id.tolist() == HEADER.rstrip().split("\t")
    assert genes.n_missing_all.tolist() == [1, 1]
    assert genes.n_missing_primary.tolist() == [0, 1]
    assert genes.n_observed_GPL30493.tolist() == [1, 1]


@pytest.mark.parametrize("text", [
    HEADER.replace("002222", "629606-GPL20078") + ROWS,
    HEADER.replace("002222", "2222") + ROWS,
    HEADER + ROWS.replace("X", "Y"), HEADER + ROWS.replace("NA", "NaN"),
    HEADER + ROWS.replace("NA", "inf"), HEADER + ROWS.replace("X\t", ""),
    HEADER + "X\t1\t1\t3\nY\t2\t2\t1\n",
])
def test_corrupt_matrix_is_rejected(tmp_path, text):
    path = tmp_path / "example.gz"
    path.write_bytes(gzip.compress(text.encode()))
    with pytest.raises(ValueError):
        read_matrix(path, select_primary(fixture()))
