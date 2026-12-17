"""Synthetic checks only. No Wu data or clinical records are required."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from phase7 import wu


def test_transfer_is_frozen_and_no_duplicate_genes_or_targets():
    x = pd.DataFrame([(f"id_{k}", f"G{i}", 1) for i, k in enumerate(wu.LINEAGES)]
                     + [("nmf_global_1", "X", 1), ("nmf_b_1", "A", 2), ("nmf_b_1", "C", 1)],
                     columns=["panel", "gene", "rank"])
    selected = wu.membership(x)
    assert "nmf_global_1" not in selected and selected["nmf_b_1"] == ["C", "A"]
    for bad in ["C", "FAP", "LRRC15"]:
        y = x.copy()
        y.loc[y.gene == "A", "gene"] = bad
        with pytest.raises(ValueError):
            wu.membership(y)
    with pytest.raises(ValueError):
        wu.lineage("nmf_unmapped_1")


def test_tumor_partial_rank_and_omissions():
    rng = np.random.default_rng(17)
    a, b, z, depth = rng.normal(size=(4, 17))
    a += z
    b += z
    x, y, v = spearmanr(a, b).statistic, spearmanr(a, z).statistic, spearmanr(b, z).statistic
    expected = (x-y*v)/np.sqrt((1-y*y)*(1-v*v))
    out = wu.associations(a, b, z, depth)
    assert out["partial"] == pytest.approx(expected)
    assert out["bulk_fraction"] == pytest.approx(y)
    loo = [spearmanr(np.delete(a, j), np.delete(z, j)).statistic for j in range(len(a))]
    assert out["fraction_loo_min"] == pytest.approx(min(loo))
    assert out["fraction_loo_max"] == pytest.approx(max(loo))
    assert np.isnan(wu.rho(a, b, np.ones_like(a)))


def test_mixtures_distinguish_fraction_and_transcript_effects():
    enriched, background = np.array([12., 15.]), np.array([1., 3.])
    assert all(t > 0 for t in wu.mixture(enriched, background))
    assert wu.mixture(background, enriched)[0] < 0
    assert wu.mixture(background, background)[0] == pytest.approx(0)
    assert wu.mixture(np.zeros(2), background)[1] == pytest.approx(0)


def test_matched_support_and_sample_order():
    ids = np.repeat(["x", "y", "z"], [41, 65, 42])
    groups = np.concatenate([np.repeat(["caf", "b"], n) for n in [[20, 21], [19, 46], [24, 18]]])
    found = wu.groups_for(groups, ["z", "x", "y"], ids, "caf", 20)
    assert len(found) == 1 and found[0][0] == 1
    assert np.array_equal(found[0][1], np.arange(20))
    assert np.array_equal(found[0][2], np.arange(20, 41))
    values = np.repeat(np.arange(8.), 20)
    chunks = np.split(np.arange(len(values)), 8)
    assert wu.split_reliability(values, chunks, 17) == pytest.approx(1)


def test_end_to_end_synthetic():
    rng = np.random.default_rng(74)
    specimens = pd.Index([f"T{i}" for i in range(10)])
    panels = {"id_"+k: ["G"+str(i)] for i, k in enumerate(wu.LINEAGES)}
    panels["nmf_caf_1"] = ["G0", "Y1", "Y2", "Y3"]
    genes = pd.Index(["G"+str(i) for i in range(7)]+["Y1", "Y2", "Y3"])
    cells = pd.DataFrame([(s, k, rng.uniform(100., 200.)) for s in specimens for k in wu.LINEAGES
                          for _ in range(rng.integers(50, 65))],
                         columns=["sample_id", "lineage", "depth"])
    x = rng.uniform(0, .1, size=(len(cells), len(genes)))
    for j, k in enumerate(wu.LINEAGES):
        x[cells.lineage == k, j] += 1.
    b = rng.uniform(.1, 1., size=(len(specimens), len(genes)))
    data = (cells, specimens, genes, x, b)
    rows = wu.analyze(panels, data)
    result = pd.DataFrame(rows["wu"]).set_index("panel")
    assert result.higher.eq(10).all() and result.n.eq(10).all()
    assert result.loc["nmf_caf_1", "shared_identity_genes"] == 1
    sensitivity = [r for r in rows["wu_sensitivity"] if r["scenario"] == "without_identity"]
    assert len(sensitivity) == 1 and sensitivity[0]["genes"] == 3
    assert sensitivity[0]["shared_identity_genes"] == 0
    assert len(rows["wu_lineages"]) == 6 * len(result)
    assert all(r["simulated"] for r in rows["wu_simulated"])
