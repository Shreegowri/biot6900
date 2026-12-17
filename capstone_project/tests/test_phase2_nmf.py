"""Synthetic unit fixtures for the discovery NMF. No study outputs are required."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from phase2 import nmf


def people():
    rows = [(study, f"{study}::{p}", i < 26)
            for study in sorted(nmf.STUDIES)
            for p, n in enumerate([19, 20, 60, 73, 95, 110])
            for i in range(n)]
    return pd.DataFrame(rows, columns=["batch", "patient_id", "supported_caf"],
                        index=[f"cell{i:05d}" for i in range(len(rows))])


def test_normalize_removes_reserved_before_size():
    raw = sparse.csr_matrix([[5, 11, 1, 1], [99, 101, 1, 1]], dtype=np.int32)
    symbols = pd.Index(["LRRC15", "FAP", "x", "y"])
    result = nmf.normalize(raw, symbols).toarray()
    np.testing.assert_allclose(result, np.log1p([[0, 0, 5000, 5000]] * 2))
    with pytest.raises(ValueError, match="Empty library"):
        nmf.normalize(sparse.csr_matrix([[3, 0, 0, 0]]), symbols)


def test_equal_loss_per_patient_and_sort_invariance():
    obs = people()
    roster, rows = nmf.draw(obs)
    assert len(roster) == len(nmf.STUDIES) * 5
    np.testing.assert_allclose(roster.sampled * roster.row_scale**2, nmf.CAP)
    assert roster.sampled.max() == nmf.CAP
    shuffled = obs.sample(frac=1, random_state=123)
    _, other = nmf.draw(shuffled)
    assert obs.index[np.concatenate(rows)].equals(shuffled.index[np.concatenate(other)])
    assert obs.index[np.concatenate(rows)].is_unique
    stricter, _ = nmf.draw(obs, minimum=50)
    assert len(stricter) == len(nmf.STUDIES) * 4
    supported, only = nmf.draw(obs, supported=True)
    assert supported.sampled.max() == 26
    assert obs.supported_caf.iloc[np.concatenate(only)].all()
    sub, _ = nmf.draw(obs, resample=True, seed=201)
    assert (sub.groupby("batch").size() == 4).all()


def test_training_features_ignore_omitted_cells_and_nuisance_genes():
    obs = people()
    roster, rows = nmf.draw(obs, omit="pal_2021")
    assert "pal_2021" not in set(roster.batch)
    symbols = pd.Index([f"G{i}" for i in range(30)] + ["MT-G", "HBA1", "RPL1", "RPS1",
                                                       "FAP", "LRRC15", "pal_only", "gao_only"])
    raw = np.ones((len(obs), len(symbols)))
    raw[:, -2] = obs.batch == "pal_2021"
    raw[:, -1] = obs.batch == "gao_2021"
    before, cols, n = nmf.training_matrix(sparse.csr_matrix(raw), symbols, roster, rows)
    assert n == 30 and set(cols) == set(range(30))
    raw[obs.batch == "pal_2021"] *= 10_000
    after, newcols, _ = nmf.training_matrix(sparse.csr_matrix(raw), symbols, roster, rows)
    np.testing.assert_array_equal(cols, newcols)
    np.testing.assert_array_equal(before, after)


def test_component_scale_and_permutation_do_not_change_panel():
    names = pd.Index(sorted(nmf.ANCHORS) + [f"G{i}" for i in range(20)])
    raw = np.ones((2, len(names)))
    raw[1, :13] = 20
    raw[0, 13:] = 30
    chosen, _, _, _, panel = nmf.factor_profile(raw, names)
    assert chosen == 1 and len(panel) == 20
    assert np.isclose(panel.weight.sum(), 1)
    assert nmf.ANCHORS.issubset(panel.symbol)
    chosen, _, _, _, transformed = nmf.factor_profile(raw[::-1] * [[10], [0.5]], names)
    assert chosen == 0
    pd.testing.assert_frame_equal(panel, transformed)


@pytest.mark.parametrize("studies", [nmf.STUDIES, nmf.WITHOUT_WANG])
def test_required_groups_and_large_study_veto(studies):
    items = [("primary", "")] + [("rank", "")] * 2 + [("restart", "")] * 2
    items += [("subsample", "")] * 10 + [("study", s) for s in sorted(studies)]
    stability = pd.DataFrame(items, columns=["kind", "held_out_study"])
    stability["fit"] = range(len(items))
    stability["passed"] = True
    stability.loc[5:6, "passed"] = False
    stability.loc[stability.held_out_study == "gao_2021", "passed"] = False
    assert nmf.decision(stability, studies)[1]
    stability.loc[7, "passed"] = False
    assert not nmf.decision(stability, studies)[1]
    stability["passed"] = True
    stability.loc[stability.held_out_study == "pal_2021", "passed"] = False
    assert not nmf.decision(stability, studies)[1]
    with pytest.raises(ValueError):
        nmf.decision(stability.iloc[:-1], studies)


@pytest.mark.parametrize("studies", [nmf.STUDIES, nmf.WITHOUT_WANG])
def test_complete_discovery_and_omission_counts(tmp_path, monkeypatch, studies):
    """Run every fit on small synthetic matrices under both allowed source rosters."""
    obs = people()
    obs = obs[obs.batch.isin(studies) & obs.patient_id.str.endswith("::2")].copy()
    obs["supported_caf"] = True
    obs["raw_row"] = np.arange(len(obs))
    obs["donor_id"] = obs.patient_id
    obs.index.name = "atlas_id"
    extra = obs.iloc[:2].copy()
    extra.index = ["extra1", "extra2"]
    extra["raw_row"] += len(obs)
    genes = sorted(nmf.ANCHORS) + [f"G{i}" for i in range(95)]
    var = pd.DataFrame({"hgnc_id": range(len(genes))}, index=genes)
    rng = np.random.default_rng(123)
    x = rng.random((len(obs), len(genes)))
    x[:, :13] += rng.random((len(obs), 1))
    x = sparse.csr_matrix(x)

    def read_fixture(name, primary):
        return (x, obs, var) if primary else (x[:2], extra, var)

    monkeypatch.setattr(nmf, "read_subset", read_fixture)
    monkeypatch.setattr(nmf, "OUT", tmp_path)
    nmf.run()
    report = json.loads((tmp_path / "nmf.json").read_text(encoding="utf8"))
    assert report["groups"]["study"]["attempted"] == len(studies)
    assert report["groups"]["study"]["minimum"] == len(studies) - 1
    assert report["primary"]["n_cells"] == len(studies) * nmf.CAP
    patients = pd.read_csv(tmp_path / "nmf_patients.tsv", sep="\t")
    assert set(patients.batch) == studies
    assert patients.study_out_score.notna().all()
