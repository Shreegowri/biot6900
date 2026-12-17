"""Check every QC link and create disjoint study-scoped CAF and sensitivity matrices."""
import json

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from audit.atlas import require
from phase2.input import OUT

FLAG_COLUMNS = ["is_caf","qc_pass","selected_caf","supported_caf",
                "extra_myofibroblast","competing_lineage","ambiguous_specimen"]
ID_COLUMNS = ["batch","donor_id","patient_id","author_cell_type"]


def align(obs, qc):
    require(qc.index.is_unique and obs.index.is_unique and len(obs)==len(qc)
            and obs.index.isin(qc.index).all(),"Unlinked or repeated cell")
    qc = qc.reindex(obs.index)
    for k in ID_COLUMNS+["is_caf","ambiguous_specimen"]:
        require(np.array_equal(qc[k].to_numpy(),obs[k].to_numpy()),f"QC key disagreement {k}")
    require(all(qc[k].dtype==bool for k in FLAG_COLUMNS), "Non-boolean QC flag")
    require(qc.selected_caf.eq(qc.is_caf & qc.qc_pass & ~qc.competing_lineage).all()
            and not (qc.supported_caf & ~qc.selected_caf).any()
            and not (qc.extra_myofibroblast & (qc.is_caf | ~qc.qc_pass |
                      qc.author_cell_type.ne("Myofibroblast"))).any()
            and not (qc.qc_pass & qc.ambiguous_specimen).any(), "Invalid CAF selection")
    return qc


def iter_csr(x, block=4096):
    ptr = x["indptr"][:].astype("int64")
    m = int(x.attrs["shape"][1])
    for i in range(0,len(ptr)-1,block):
        j = min(i+block,len(ptr)-1)
        ix = slice(ptr[i],ptr[j])
        yield i,j,sparse.csr_matrix((x["data"][ix], x["indices"][ix],
                                      ptr[i:j+1]-ptr[i]),shape=(j-i,m))


def main():
    q = pd.read_csv(OUT/"qc.tsv.gz", sep="\t", usecols=["atlas_id"]+ID_COLUMNS+FLAG_COLUMNS,
                    index_col="atlas_id",keep_default_na=False)
    with h5py.File(OUT/"discovery.h5ad") as f:
        obs, var = read_elem(f["obs"]),read_elem(f["var"])
        qc = align(obs,q)
        obs["supported_caf"] = qc.supported_caf
        obs["selected_caf"] = qc.selected_caf
        mask = (qc.selected_caf | qc.extra_myofibroblast).to_numpy()
        chunks = [x[mask[i:j]] for i,j,x in iter_csr(f["X"]) if mask[i:j].any()]
    a = ad.AnnData(sparse.vstack(chunks,format="csr"),obs=obs[mask].copy(),var=var)
    summary = {}
    for key,flag in [("cafs", True), ("myofibroblasts", False)]:
        part = a[a.obs.selected_caf.eq(flag)].copy()
        require(part.obs_names.is_unique and part.n_obs>0 and part.X.sum(axis=1).min()>0,
                "Empty subset or cell")
        part.write_h5ad(OUT/f"{key}.h5ad",compression="lzf")
        sizes = part.obs.patient_id.value_counts()
        summary[key] = dict(cells=part.n_obs, patients=int((sizes>0).sum()),
                            patients_20=int((sizes>=20).sum()),patients_50=int((sizes>=50).sum()),
                            entries=part.X.nnz)
    (OUT/"select.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(summary,flush=True)


if __name__ == "__main__":
    main()
