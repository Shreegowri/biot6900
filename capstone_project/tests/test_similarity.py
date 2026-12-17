"""Synthetic, nonbiological fixtures for the within-study similarity audit."""
import numpy as np
import pandas as pd
import pytest

from audit.similarity import inspect_profiles


def identities():
    return pd.DataFrame(
        {"patient_id": ["patient-a", "patient-b", "patient-a", "patient-c"],
         "platform": ["p1", "p1", "p2", "p2"]},
        index=["a", "b", "c", "d"],
    )


def test_review_only_pair_count_disjointness_and_incomplete_row():
    x = np.array([[1., 1., -1., -1.], [2., 2., -1., -3.], [-3., -3., 2., 4.],
                  [-4., 0., np.nan, 2.]])
    original = x.copy()
    output, rows = inspect_profiles("synthetic", identities(), x)
    assert output["features_complete"] == 3
    assert output["profile_pairs"] == 6
    assert output["same_label_pairs"] == 1
    # A shared label is always kept, even below threshold. A high correlation
    # on different IDs must not collapse the observed IDs.
    assert any(row[1:3] == ["a", "c"] and row[5] and row[7] < 0 for row in rows)
    assert any(row[1:3] == ["a", "b"] and not row[5] and row[7] == 1 for row in rows)
    assert output["participant_labels"] == 3
    np.testing.assert_equal(x, original)
    assert inspect_profiles("synthetic", identities(), x + np.arange(4)[:, None]) == (output, rows)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1.0])
def test_no_undefined_similarity(value):
    with pytest.raises(ValueError):
        inspect_profiles("synthetic", identities(), np.full((3, 4), value))


def test_duplicate_profile_names_rejected():
    info = identities()
    info.index = ["a", "b", "b", "d"]
    with pytest.raises(ValueError, match="profile IDs"):
        inspect_profiles("synthetic", info, np.ones((3, 4)))
