"""Decide which panels meet the tissue and assay checks before fitting any response model."""
from hashlib import sha256
import json
import pandas as pd
from phase7.common import OUT, require, check, load, write


def review():
    h = load("identity_holdout")
    w = load("wu").set_index("panel", verify_integrity=True)
    q = load("nmf_quality").set_index("panel", verify_integrity=True)
    genes = check(load("transfer"))
    require(set(genes.panel) == set(w.index), "Incomplete Wu panel roster")
    sets = {k:set(v.gene) for k,v in genes.groupby("panel")}
    rows, identities, programs = {}, [], []
    for k, f in load("coverage").groupby("panel"):
        reasons = []
        rows[k] = dict(panel=k, discovery=len(f), transferred=len(sets.get(k,[])))
        if k not in sets:
            rows[k].update(reason="insufficient_assay_coverage")
            continue
        r = w.loc[k]
        require(r.genes == len(sets[k]), "Changed Wu panel length")
        if r.n < 8:
            reasons.append("few_pairs")
        if k.startswith("id_"):
            gaps = h.loc[h.panel.eq(k),"median_gap"].dropna()
            if (gaps>0).sum()<3 or (gaps>0).mean()<=.5:
                reasons.append("study_separation")
            if not (r.higher_fraction>=.75 and r.bulk_fraction>0):
                reasons.append("weak_identity_transfer")
            if k=="id_epithelial":
                reasons.append("context_only")
            if not reasons:
                identities.append(k)
        else:
            t = q.loc[k]
            if not (t.converged and t.omit_supported>=3 and t.restart_min_cosine>=.65
                    and max(t.rank_low_cosine,t.rank_high_cosine)>=.65):
                reasons.append("unstable")
            if not (t.study_eta2<.5 and abs(t.depth_rho)<.5):
                reasons.append("study_or_depth")
            if t.subtype_eta2>=.5:
                reasons.append("subtype")
            if not (r.partial>=.3 and r.partial_loo_min>0):
                reasons.append("weak_partial_transfer")
            if not reasons:
                programs.append(k)
        rows[k]["reason"] = ",".join(reasons)
    accepted = []
    used = set.union(set(), *(sets[k] for k in identities))
    for k in sorted(programs, key=lambda k:(-q.loc[k,"omit_supported"],-q.loc[k,"omit_median_cosine"],k)):
        if len(sets[k]&used)*2>=len(sets[k]):
            rows[k]["reason"]="identity_overlap"
        elif any(w.loc[k,"lineage"]==w.loc[z,"lineage"] for z in accepted):
            rows[k]["reason"]="second_program"
        elif any(2*len(sets[k]&sets[z])>=min(len(sets[k]),len(sets[z])) for z in accepted):
            rows[k]["reason"]="program_overlap"
        else:
            accepted.append(k)
    panels = identities+accepted
    registry = pd.DataFrame(rows.values())
    registry["included"] = registry.panel.isin(panels)
    require(registry.included.equals(registry.reason.eq("")), "Unexplained exclusion")
    registry.loc[registry.included,"reason"]="eligible"
    selected = genes[genes.panel.isin(panels)].copy()
    selected["weight"] = 1./selected.groupby("panel").gene.transform("size")
    return registry, selected


def main():
    registry, selected = review()
    write(registry, "registry")
    write(selected, "selected")
    print(registry.to_string(index=False))
    names = ["identity","nmf","identity_holdout","nmf_quality","transfer","coverage",
             "concordance","wu","wu_sensitivity","registry","selected"]
    digests = {s:sha256((OUT/(s+".tsv")).read_text(encoding="utf8").encode()).hexdigest() for s in names}
    (OUT/"lock.json").write_text(json.dumps(digests, sort_keys=True, indent=2)+"\n", encoding="utf8")


if __name__=="__main__":
    main()
