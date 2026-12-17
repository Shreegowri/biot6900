"""Synthetic checks of matched denominators plus published aggregate checks."""
import numpy as np
import pandas as pd
import pytest

from phase7.common import PUBLIC, load
from phase7.targets import counts_from_log, selected, summarize


def test_wu_count_recovery():
    x = np.array([[0, 1], [3, 2]])
    d = np.array([1500, 2467])
    np.testing.assert_array_equal(counts_from_log(np.log1p(x * 10000/d[:, None]), d), x)
    with pytest.raises(ValueError):
        counts_from_log(np.log1p((x+.15) * 10000/d[:, None]), d)


def test_synthetic_donor_weights_coverage_origin_and_cutoffs():
    labels, observed = [], []
    for donor, b, plasma, other in [("a", 20, 20, 30), ("b", 50, 0, 20), ("c", 19, 0, 30)]:
        for major, count in [("B-cells", b), ("Plasmablasts", plasma), ("CAFs", other)]:
            labels.extend([(donor, major, "caf" if major == "CAFs" else "b")] * count)
            observed.extend([0 if donor != "a" else {"CAFs": 1, "B-cells": 2, "Plasmablasts": 0}[major]]*count)
    cells = pd.DataFrame(labels, columns=["sample_id", "celltype_major", "lineage"])
    cells["cell_id"] = cells.index
    d, c = summarize(cells, ["b", "a", "c"], pd.Index(["G"]), np.array(observed)[:, None],
                     {"id_b": ["G"]})
    r = d.set_index("min_counts")
    assert r.tumors.eq(2).all() and r.tumors_positive.eq(1).all()
    assert r.coverage.eq(.25).all()
    assert r.loc[1, "lineage_share"] == pytest.approx(20/50)
    assert r.loc[2, "lineage_share"] == 1.
    assert c[c.second == "Plasmablasts"].tumors.eq(1).all()


def test_released_targets():
    panels = selected()
    d = load("targets", PUBLIC)
    c = load("targets_lineages", PUBLIC)
    assert len(d) == 18 and len(c) == 116
    assert not d.duplicated(["gene", "min_counts"]).any()
    assert not c.duplicated(["gene", "min_counts", "first", "second"]).any()
    assert d.tumors.eq(d.panel.map({"id_b": 17, "id_myeloid": 19})).all()
    assert (d.higher <= d.tumors).all() and (d.tumors_positive <= d.tumors).all()
    assert (c.higher + c.ties <= c.tumors).all()
    assert d.groupby("panel").gene.unique().apply(list).to_dict() == panels
    for field in ("coverage", "background", "lineage_share"):
        assert d[field].between(0, 1).all()
    for field in ("coverage", "background", "tumors_positive"):
        wide = d.pivot(index="gene", columns="min_counts", values=field)
        assert wide[1].ge(wide[2]).all()


def test_rebuild_validates_targets_after_selection(monkeypatch):
    from phase7 import run
    calls = []
    monkeypatch.setattr(run, "run", lambda module, *args: calls.append(module))
    monkeypatch.setattr(run, "validate", lambda files: calls.append(tuple(files)))
    run.main(4, False)
    assert calls.index("registry") < calls.index("targets") < calls.index(tuple(run.TARGETS))
    assert calls.index(tuple(run.TARGETS)) < calls.index("clinical")
    calls.clear()
    run.main(4, True)
    assert tuple(run.TARGETS) in calls and "targets" not in calls and "clinical" not in calls
