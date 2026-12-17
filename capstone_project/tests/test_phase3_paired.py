"""Synthetic fixtures for assay alignment, rank calculations and paired resampling."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from phase3 import paired


def tiny_inputs():
    ids = ["T1", "T10", "T2", "T4"]
    samples = pd.DataFrame({
        "sample_id": ids, "case_id": list("abcd"), "gsm": list("erfg"), "biosample": list("hikj"),
        "n_cells": [3, 3, 3, 3], "n_caf": [2, 2, 2, 2],
        "naive_paired": [True, True, False, False], "bulk_matched": [True, True, True, False],
        "treatment_status": ["Naïve", "Naïve", "Treated", "Naïve"]})
    rows = [(sid, sid + "_" + str(j), j < 2, "CAFs" if j < 2 else "other", 100, 5*i + j, 9*i + j)
            for i, sid in enumerate(ids) for j in range(3)]
    cells = pd.DataFrame(rows, columns=["sample_id", "cell_id", "is_caf", "celltype_major",
                                        "depth", "nmf_score", "marker_score"])
    bulk = pd.DataFrame({"sample_id": ids[:3], "nmf_score": [1., 2., 3.],
                         "marker_score": [4., 5., 6.], "pan_score": [7., 8., 9.],
                         "pan_no_lum_score": [0.2, 0.7, 0.3], "depth": [98., 120., 95.]})
    return samples, cells, bulk


def test_exact_keys_and_mean_after_cell_scoring():
    samples, cells, bulk = tiny_inputs()
    result = paired.assemble(samples, cells.sample(frac=1, random_state=45), bulk.iloc[::-1])
    assert result.sample_id.tolist() == ["T1", "T10"]
    np.testing.assert_allclose(result.caf_fraction, 2/3)
    np.testing.assert_allclose(result.caf_nmf, [.5, 5.5])
    np.testing.assert_allclose(result.bulk_nmf, [1, 2])


@pytest.mark.parametrize("issue", ["duplicate", "missing", "prefix", "denominator",
                                    "treated", "label", "nan", "person"])
def test_reject_invalid_links(issue):
    samples, cells, bulk = tiny_inputs()
    if issue == "duplicate":
        bulk = pd.concat([bulk, bulk.iloc[:1]])
    elif issue == "missing":
        bulk = bulk.iloc[1:]
    elif issue == "prefix":
        cells.loc[0, "sample_id"] = "T10"
    elif issue == "denominator":
        samples.loc[0, "n_cells"] = 6
    elif issue == "treated":
        samples.loc[2, "naive_paired"] = True
    elif issue == "label":
        cells.loc[0, "celltype_major"] = "other"
    elif issue == "nan":
        cells.loc[0, "nmf_score"] = np.nan
    elif issue == "person":
        samples.loc[0, "case_id"] = "b"
    with pytest.raises(ValueError):
        paired.assemble(samples, cells, bulk)


def reference_partial(x, y, cov):
    # Independent implementation with an explicit intercept and least-squares solver.
    design = np.column_stack([np.ones(len(cov)), stats.rankdata(cov)])
    ranks = stats.rankdata(np.column_stack([x, y]), axis=0)
    residual = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
    if np.min(np.linalg.norm(residual, axis=0)) < 1e-10:
        return np.nan
    return np.corrcoef(residual, rowvar=False)[0, 1]


def test_midrank_residuals_and_comparator_on_same_target():
    values = np.random.default_rng(711).integers(0, 9, size=(3, 19, 7))
    out = paired.statistics(values)
    for i, (bn, bm, cn, cm, abundance, pan, restricted) in enumerate(values.transpose(0, 2, 1)):
        np.testing.assert_allclose(out["nmf", "bulk_caf"][i], stats.spearmanr(bn, cn).statistic)
        for cov, metric in [(abundance, "partial_bulk_caf"), (pan, "partial_pan"),
                            (restricted, "partial_pan_no_lum")]:
            np.testing.assert_allclose(out["nmf", metric][i], reference_partial(bn, cn, cov))
        diff = reference_partial(bn, cm, abundance) - reference_partial(bm, cm, abundance)
        np.testing.assert_allclose(out["common_reference_difference", "partial_bulk_caf"][i], diff)


def test_constant_rank_or_collinear_residual_is_undefined():
    values = np.random.default_rng(3).random((2, 14, 7))
    values[0, :, 4] = 1
    values[1, :, 4] = values[1, :, 0]
    out = paired.statistics(values)
    assert np.isnan(out["nmf", "partial_bulk_caf"]).all()
    assert np.isfinite(out["nmf", "bulk_caf"]).all()
    assert np.isnan(out["nmf", "bulk_abundance"][0])
    assert np.isclose(out["nmf", "bulk_abundance"][1], 1)


def test_matched_bootstrap_differences_rerank_and_omit_entire_patients():
    n, reps = 12, 70
    values = np.random.default_rng(19).random((n, 7))
    frame = pd.DataFrame(values, columns=paired.VARS)
    frame["n_caf"] = 21
    frame["sample_id"] = frame["case_id"] = [f"S{i:02d}" for i in range(n)]
    result, influence = paired.summarize(frame.iloc[::-1], minimum=20, draws=reps)
    index = np.random.default_rng(31020).integers(n, size=(reps, n))
    def diff(v):
        return reference_partial(v[:, 0], v[:, 2], v[:, 4]) - reference_partial(
            v[:, 1], v[:, 3], v[:, 4])
    query = "metric == 'partial_bulk_caf' and comparison == 'nmf_minus_marker'"
    point = result.query(query).iloc[0]
    boot = np.array([diff(values[ids]) for ids in index])
    # One prespecified synthetic resample has perfectly collinear bulk and abundance ranks.
    assert point.valid_bootstrap == np.isfinite(boot).sum() == reps - 1
    np.testing.assert_allclose([point.lo, point.hi], np.nanquantile(boot, [.025, .975]))
    np.testing.assert_allclose(point.estimate, diff(values))
    loo = influence.query(query)
    assert loo.omitted.tolist() == list(frame.sample_id)
    np.testing.assert_allclose(loo.estimate, [diff(np.delete(values, i, axis=0)) for i in range(n)])
    assert len(influence) == len(result) * n
