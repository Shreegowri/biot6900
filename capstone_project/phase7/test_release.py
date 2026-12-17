"""Aggregate-only cross-checks. No patient files or Office programs."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from phase7.common import PUBLIC, load, RESERVED, LINEAGES
from phase7.concordance import evaluate
from phase7.evaluate import effects
from phase7.transfer import screen
from phase7.clinical import design


def data(k):
    return load(k, PUBLIC)


def test_locked_assay_roster_and_biology():
    for k,v in json.loads((PUBLIC/"lock.json").read_text(encoding="utf8")).items():
        assert sha256((PUBLIC/(k+".tsv")).read_text(encoding="utf8").encode()).hexdigest()==v
    cov, trans, chosen = [data(z) for z in ("coverage","transfer","selected")]
    assert len(set(cov.panel))==28 and set(cov.panel)-set(trans.panel)=={"nmf_b_2"}
    assert not (set(cov.gene)&RESERVED)
    assert not trans.duplicated(["panel","gene"]).any()
    assert set(chosen.panel)=={"id_"+k for k in LINEAGES if k!="epithelial"}
    assert chosen.gene.is_unique
    np.testing.assert_allclose(chosen.groupby("panel").weight.sum(),1)
    assert (data("registry").included.sum()==6)
    assert set(trans.panel)==set(data("spatial").panel)==set(data("wu").panel)
    assert data("wu_simulated").simulated.all()
    assert data("wu").n.between(8,19).all()
    assert data("spatial").eligible.le(94).all()
    assert len(data("identity_holdout").dropna(subset=["median_gap"]))==31
    assert data("nmf_quality").converged.all()
    assert data("nmf_quality").shape[0]==28


def test_coverage_never_backfills_synthetic_missing_genes():
    f = pd.DataFrame(dict(panel="id_a", gene=list("ABCDE"),rank=range(1,6)))
    masks = dict(sc=set("ABCDE"),bulk=set("ABCD"))
    x = pd.Series(dict(A=955,B=955,C=955,D=900,E=955))
    assert screen(f,masks,x,955)[1].empty
    x.D = 955
    assert screen(f,masks,x,955)[1].gene.tolist()==list("ABCD")


def test_replay_cross_method():
    assert data("concordance").shape[0]==49
    rebuilt = evaluate(data("identity_scores"),data("global_scores"),data("identity"),data("nmf"))
    pd.testing.assert_frame_equal(rebuilt,data("concordance"),check_dtype=False,atol=1e-11,rtol=0)


def test_release_performance_and_hierarchy():
    m = data("clinical/metrics")
    s = data("clinical/summary").set_index("model", verify_integrity=True)
    audit = json.loads((PUBLIC/"clinical/audit.json").read_text(encoding="utf8"))
    panels = data("selected").groupby("panel").gene.apply(list).to_dict()
    assert all(audit["panels"][k]==v for k,v in panels.items())
    variants, both = design(panels)
    assert set(s.index) == {"M0"}|{"ridge_"+k for k in variants}|{"nn_"+k for k in both}
    assert "M4" not in variants and "M5" not in variants and "I" not in variants["M3"].split()
    assert not m.duplicated(["model","repeat"]).any() and m.n.eq(955).all() and m.events.eq(307).all()
    assert m.groupby("model").size().eq(20).all()
    metrics=["brier","roc_auc","average_precision","log_loss","mean_prediction","calibration_slope"]
    pd.testing.assert_frame_equal(m.groupby("model")[metrics].mean(),s[metrics].sort_index(),
                                  atol=1e-12,rtol=0)
    pd.testing.assert_frame_equal(pd.DataFrame(effects(m)),data("clinical/paired"),rtol=0,atol=1e-12)
    d=data("clinical/subgroups")
    for k,g in d[d.axis.eq("subtype")].groupby("model"):
        assert g.n.sum()==955 and g.events.sum()==307
        np.testing.assert_allclose(np.average(g.brier,weights=g.n),s.loc[k,"brier"],atol=1e-12,rtol=0)
