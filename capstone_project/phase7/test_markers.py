"""Synthetic controls only. No source cohorts are required."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from phase7.markers import CLASSES, Discovery, RESERVED, choose, evaluate, select


def synthetic():
    labs = np.repeat(["a", "b", "c", "d", "e"], 6)
    n = np.full((len(labs), len(CLASSES)+1), 30)
    marker = [f"test_{k}_{j:02d}" for k in range(len(CLASSES)) for j in range(10)]
    genes = pd.Index(marker + sorted(RESERVED) + ["RPL1", "MT-G", "shared"])
    counts = np.zeros((*n.shape, len(genes)), dtype=np.int32)
    for k in range(len(CLASSES)):
        counts[:, k, k*10:(k+1)*10] = 15
    counts[:, 0, len(marker):] = 30
    counts[:, 1, -1] = 30   # Exact specificity tie between two named lineages.
    return genes, labs, n, counts


def test_size_rule_uses_between_study_se():
    x = np.array([[.19, .19, .19], [.15, .2, .25], [.14, .13, .12]])
    assert choose([5, 10, 15], x)[0] == 5
    x[0] = .1
    assert choose([5, 10, 15], x)[0] == 10


def test_disjoint_exclusions_and_heldout_separation():
    data = Discovery(*synthetic())
    out = evaluate(data)
    ids = out["identity"]
    assert ids.gene.is_unique and ids.gene.str.startswith("test_").all()
    assert len(ids) == 35 and (ids.groupby("panel").size() == 5).all()
    held = out["identity_holdout"]
    assert len(held) == 35 and (held.compared_donors == 6).all()
    assert (held.training_donors == 24).all()
    np.testing.assert_allclose(held.median_gap, .5)
    np.testing.assert_allclose(held.jaccard, 1)
    scores = out["identity_scores"].set_index("gene")
    assert scores.loc["test_0_00", "caf"] == .5
    assert scores.loc["test_0_00", "tnk"] == pytest.approx(-.5/7)
    assert scores.loc["test_0_00", "detection"] == pytest.approx(.5/8)


def test_outer_study_cannot_change_its_own_panel():
    genes, labs, n, counts = synthetic()

    def panel():
        data = Discovery(genes, labs, n, counts.copy())
        fits = {frozenset(["a", *x]): data.fit(["a", *x])
                for i in (0, 1) for x in combinations("bcde", i)}
        traces = []
        cols, status = select(data, fits, "a", 0, traces)
        assert status == "selected"
        gap = data.measure(0, "a", cols)[0]
        return list(cols), traces, gap

    before = panel()
    counts[labs == "a", 0, :10] = 0
    counts[labs == "a", 1, :10] = 30
    after = panel()
    assert before[:2] == after[:2]
    assert (before[2] > 0).all() and (after[2] < 0).all()


def test_invalid_denominator_fails():
    genes, labs, n, counts = synthetic()
    counts[0, 0, 0] = 31
    with pytest.raises(ValueError, match="Detection axes"):
        Discovery(genes, labs, n, counts)
