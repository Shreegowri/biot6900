"""Synthetic checks for the independent, purely discovery-side NMF analysis."""
import numpy as np
import pandas as pd
from scipy import sparse

from phase7 import nmf


def test_case_sampling_does_not_depend_on_input_order_or_other_donors():
    q = pd.DataFrame(dict(patient_id=["a"]*50 + ["b"]*19 + ["c"]*25,
                          lineage=["endo"]*50 + ["caf"]*44),
                     index=[f"cell_{i}" for i in range(94)])
    q["draw"] = nmf.sample(q)
    perm = q.sample(frac=1, random_state=51)
    np.testing.assert_array_equal(perm.draw, nmf.sample(perm))
    np.testing.assert_array_equal(q.draw[:50], nmf.sample(q.iloc[:50]))
    assert q.loc[q.draw.gt(0)].groupby("patient_id").size().to_dict() == {"a": 32, "c": 25}
    assert q.draw.between(1, 16).sum() == 32


def test_weighting_preserves_equal_lineages_and_moderates_study_size():
    q = pd.DataFrame(dict(batch=["s"]*6 + ["t"]*2 + ["s"]*2,
                          lineage=["caf"]*8 + ["endo"]*2,
                          patient_id=["a", "a", "b", "b", "c", "d", "x", "x", "a", "a"]))
    q["w"] = nmf.weights(q)
    np.testing.assert_allclose(q.groupby("lineage").w.sum(), [5., 5.])
    subset = q[q.lineage == "caf"]
    mass = subset.groupby("batch").w.sum()
    assert np.isclose(mass.s, 2*mass.t)
    np.testing.assert_allclose(subset[subset.batch == "s"].groupby("patient_id").w.sum(), 5./6.)


def test_omitted_study_cannot_affect_hvg_selection_or_weighting():
    genes = pd.Index([f"g{i}" for i in range(750)])
    rng = np.random.default_rng(3)
    data = rng.uniform(0, 4, (180, len(genes)))
    q = pd.DataFrame(dict(batch=np.repeat(["s", "t", "u"], 60),
                          lineage="caf", patient_id=np.repeat(np.arange(9), 20),
                          draw=np.tile(np.arange(1, 21), 9)))
    a, left, _, weights = nmf.matrix(q, sparse.csr_matrix(data), genes, "caf", "u")
    data[-60:] *= 100
    b, right, _, perturbed = nmf.matrix(q, sparse.csr_matrix(data), genes, "caf", "u")
    assert left.equals(right) and len(left) == 600
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(weights, perturbed)


def test_unique_panel_assignment_and_permutation_matching():
    genes = pd.Index([f"g{i}" for i in range(60)])
    raw = np.repeat(np.eye(3), 20, axis=1)
    unit, x, panel = nmf.profiles(raw, genes)
    assert len({g for part in panel for g in part}) == 30
    np.testing.assert_allclose(np.linalg.norm(unit, axis=0), 1.)
    smaller = x.iloc[2:, [2, 0]]
    pairs = nmf.matching(x, smaller)
    assert pairs[0][0] == 1 and pairs[2][0] == 0 and 1 not in pairs
    assert 0 < pairs[0][1] < 1 and np.isclose(pairs[2][1], 1.)


def _worker_array_info(values):
    return isinstance(values, np.memmap), int(values.sum())


def test_workers_receive_large_arrays_without_temporary_mappings():
    # Synthetic array exceeds joblib's default 1 MiB threshold.
    values = np.ones(300_000, dtype=np.int32)
    tasks = (nmf.delayed(_worker_array_info)(values) for _ in range(2))
    assert nmf.run_parallel(tasks, jobs=2) == [(False, len(values))] * 2
