"""Compare marker selection with NMF on the same donors.

I shuffled genes with similar detection rates to check how much overlap
to expect by chance. Both methods used the same people, so this comparison
cannot serve as independent validation."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from phase7.common import load, write, check, require, LINEAGES


def evaluate(a, b, markers, programs, draws=5000, seed=721069):
    a = a.set_index("gene", verify_integrity=True)
    b = b.set_index("gene", verify_integrity=True).sort_index()
    require(set(b.index) <= set(a.index) and len(b)>=100, "Unaligned axes")
    a = a.loc[b.index]
    w = b.to_numpy()
    v = a[list(LINEAGES)].to_numpy().clip(min=0)
    norms = np.linalg.norm(w,axis=0)[None,:]*np.linalg.norm(v,axis=0)[:,None]
    require((norms>0).all() and (w>=0).all(), "Empty component")
    def members(d, names):
        return np.array([b.index.isin(d.loc[d.panel.eq(c),"gene"]) for c in names],dtype=int).T
    left = members(markers, ["id_"+k for k in LINEAGES])
    right = members(programs, b.columns)
    require((right.sum(0)==10).all(), "NMF panel off common axis")
    cosine, overlap = (v.T @ w)/norms, left.T @ right
    bins = pd.qcut(a.detection, 10, labels=False, duplicates="drop").to_numpy()
    require(np.isfinite(bins).all(), "Invalid detection strata")
    groups = [np.flatnonzero(bins == g) for g in np.unique(bins)]
    rng = np.random.default_rng(seed)
    count, hits = np.zeros_like(overlap), np.zeros_like(overlap)
    ix = np.arange(len(b))
    for _ in range(draws):
        for g in groups:
            ix[g] = rng.permutation(g)
        count += (v[ix].T @ w)/norms >= cosine-1e-12
        hits += (left[ix].T @ right) >= overlap
    q = false_discovery_control((np.r_[count.ravel(),hits.ravel()]+1)/(draws+1))
    qc, qh = q.reshape(2,*count.shape)
    rows = []
    for i, group in enumerate(LINEAGES):
        for j, panel in enumerate(b.columns):
            shared = b.index[(left[:,i] * right[:,j]).astype(bool)]
            k = int(left[:,i].sum())
            rows.append(dict(lineage=group, factor=panel, universe=len(b),
                marker_size=int(markers.panel.eq("id_"+group).sum()), eligible_markers=k,
                shared=len(shared), symbols=",".join(shared) or "none",
                jaccard=len(shared)/(k+10-len(shared)) if k else np.nan, cosine=cosine[i,j],
                cosine_tail=(1+count[i,j])/(draws+1), cosine_bh=qc[i,j],
                overlap_tail=(1+hits[i,j])/(draws+1) if k else np.nan,
                overlap_bh=qh[i,j] if k else np.nan, permutations=draws))
    return pd.DataFrame(rows)


def main():
    results = evaluate(load("identity_scores"),load("global_scores"),
                       check(load("identity")),check(load("nmf")))
    require(len(results)==49, "Missing comparison")
    write(results,"concordance")
    print(results.loc[results.groupby("lineage").cosine.idxmax()].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
