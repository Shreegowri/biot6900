"""Check which genes the Wu and I-SPY2 assays can measure without using pCR labels."""
import pandas as pd
from phase2.input import table
from phase3.base import mapped
from phase3.trial import cohort
from phase4d.expression import expression
from phase7.common import load, write, check, LINEAGES, require


def screen(frame, masks, counts, n):
    f = check(frame.copy())
    for a, eligible in masks.items():
        f[a] = f.gene.isin(eligible)
    f["observed"] = f.gene.map(counts).fillna(0).astype(int)
    f["available"] = f[list(masks)].all(axis=1) & f.observed.ge(0.95*n)
    sizes = f.groupby("panel").available.agg(["size", "sum"])
    f["panel_ok"] = f.panel.isin(sizes.index[(sizes["sum"]>=3) &
                                            (sizes["sum"]>=.7*sizes["size"])])
    return f, f.loc[f.panel_ok & f.available, ["panel", "gene", "rank"]]


def main():
    a, b = load("identity"), load("nmf")
    b = b.loc[~b.panel.str.startswith("nmf_global_")]
    require(a.gene.is_unique and set(a.panel) <= {"id_"+k for k in LINEAGES}
            and set(b.panel.str.split("_").str[1]) == set(LINEAGES), "Lineage or gene axis changed")
    f = pd.concat([a, b], ignore_index=True)[["panel","gene","rank"]]
    masks = {}
    for assay in ("sc","bulk"):
        k = table("crosswalk/wu_"+assay+"_features.tsv.gz")
        masks[assay] = set(k.loc[k.one_to_one.eq("True"),"reference_symbol"])
    _, original = cohort()
    x = expression(sorted(set(f.gene)), original, keep_incomplete=True)
    require(len(x)==955 and x.index.equals(original.index), "Trial roster")
    audit, selected = screen(f, masks, x.count(), len(x))
    for assay in masks:
        mapped(assay, sorted(set(selected.gene)))
    write(audit,"coverage")
    write(selected,"transfer")
    print("Eligible assay projections",selected.panel.nunique(),"of",f.panel.nunique())


if __name__ == "__main__":
    main()
