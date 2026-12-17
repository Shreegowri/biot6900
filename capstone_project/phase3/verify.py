"""Release checks, including independent calculations on patient and section summaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from audit.atlas import require
from audit.snapshot import fingerprint
from audit.wu import RAW, read_bulk
from phase3.base import OUT, load, panels, mapped
from phase3.trial import cohort, LOCK

PUBLIC=LOCK.parent


def read(name):
    return pd.read_csv(OUT/f"{name}.tsv",sep="\t")


def partial(x,y,z):
    """Alternative computation from the three pairwise rank correlations."""
    xy=spearmanr(x,y).statistic
    xz=spearmanr(x,z).statistic
    yz=spearmanr(y,z).statistic
    return (xy-xz*yz)/np.sqrt((1-xz*xz)*(1-yz*yz))


def crosscheck():
    cohort()
    samples=load("samples")
    pairs=read("paired_tumors")
    require(pairs.sample_id.is_unique and set(pairs.sample_id)==set(samples.loc[samples.naive_paired,"sample_id"]),
            "Incorrect pair membership")
    cell=load("cells")
    caf=cell[cell.celltype_major.eq("CAFs")]
    # Independent gene-by-gene computation on the original fractional bulk table.
    raw=read_bulk(RAW)
    w,genes=panels()
    genes_by_row=dict(zip(genes,mapped("bulk",genes)))
    denom=raw.drop(index=[genes_by_row[t] for t in ["FAP","LRRC15"]]).sum()
    bulk=load("bulk").set_index("sample_id")
    results=read("paired_correlations")
    for name in ["nmf","marker"]:
        score=name+"_score"
        expected=sum(weight*np.log1p(raw.loc[genes_by_row[g]]/denom*10000)
                     for g,weight in w[score].items())
        np.testing.assert_allclose(bulk[score],expected.loc[bulk.index],atol=1e-11,rtol=1e-11)
        np.testing.assert_allclose(pairs["bulk_"+name],expected.loc[pairs.sample_id],atol=1e-11)
        np.testing.assert_allclose(pairs["caf_"+name],caf.groupby("sample_id")[score].mean().loc[pairs.sample_id])
        for depth in [1,20,50]:
            s=pairs[pairs.n_caf>=depth]
            r=partial(s["bulk_"+name],s["caf_"+name],s.n_caf/s.n_cells)
            saved=results[(results.metric=="partial_bulk_caf") & (results.min_cafs==depth)
                          & (results.comparison==name)]
            require(len(saved)==1 and saved.n.iloc[0]==len(s) and abs(saved.estimate.iloc[0]-r)<1e-12,
                    "Independent rank estimate differs")
    targets=read("targets_coverage")
    untreated=set(samples.loc[samples.treatment_status=="Naïve","sample_id"])
    require(not targets.duplicated(["sample_id","marker"]).any() and len(targets)==2*len(untreated),
            "Unexpected target support")
    cell_cases=set(targets.loc[targets.n_caf.ge(20),"sample_id"])
    pair_cases=set(pairs.sample_id)
    require(len(cell_cases)==len(pair_cases)==19 and len(cell_cases & pair_cases)==17
            and cell_cases|pair_cases==untreated, "Two 19-case analyses have different membership")
    for gene in ["FAP","LRRC15"]:
        g=targets[targets.marker==gene].set_index("sample_id")
        require(set(g.index)==untreated,"Wrong target cases")
        all_hits=cell[cell[gene+"_counts"]>0].groupby("sample_id").size().reindex(g.index,fill_value=0)
        hits=caf[caf[gene+"_counts"]>0].groupby("sample_id").size().reindex(g.index,fill_value=0)
        require(g.detected_cafs.eq(hits).all() and g.detected_all.eq(all_hits).all()
                and g.covered.eq((hits>=3)&(hits/g.n_caf>=.05)).all(),"Marker denominator mismatch")
    sections=read("spatial_coordinates")
    require(len(sections)==6 and sections.section_id.is_unique and sections.usable.sum()==15599,
            "Unexpected spatial coverage")
    require(set(sections.overlap_sample_id.dropna())<=set(pairs.sample_id),"Shared tumor mismatch")
    c=read("spatial_contrasts")
    main=c[c.dominant & (c.grid=="primary") & c.metric.eq("nmf_score")]
    require(len(main)==6 and main.estimable.sum()==4 and main.local_delta.notna().equals(main.estimable),
            "Unqualified spatial contrast")
    # Recreate the public summary without releasing individual leave-one-out IDs.
    public=pd.read_csv(PUBLIC/"paired_summary.tsv",sep="\t")
    pd.testing.assert_frame_equal(public,results.drop(columns="loo_influential"),rtol=1e-8,atol=1e-10,
                                  check_dtype=False)


def main():
    expected=json.loads((PUBLIC/"fingerprints.json").read_text(encoding="utf8"))
    observed={p.relative_to(OUT).as_posix():fingerprint(p) for p in sorted(OUT.rglob("*"))
              if p.is_file() and p.name.endswith((".tsv",".tsv.gz",".json"))}
    diff=[k for k in sorted(set(observed)|set(expected)) if observed.get(k)!=expected.get(k)]
    require(not diff and len(observed)==26,f"Inspect changed outputs: {diff}")
    # The manifest covers all 26 outputs, including the per-section contrasts.
    crosscheck()
    print("Verified 26 Phase 3 outputs, paired rank estimates, original bulk measurements,"
          " target counts, sections, public summaries and the 955-person trial lock.")


if __name__=="__main__":
    main()
