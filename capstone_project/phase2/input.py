"""Extract the Phase 1 discovery patients from raw/X in bounded blocks."""
import json
from pathlib import Path

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from audit.atlas import require
from audit.fetch import check, LOCK, RAW, manifest
from audit.snapshot import fingerprint, REFERENCE

OUT = Path("work/phase2")
RAW_FILE = "atlas/global.h5ad"


def table(name, cols=None):
    f = Path("data/derived") / name
    expected = json.loads(REFERENCE.read_text(encoding="utf8"))[f.as_posix()]
    require(fingerprint(f) == expected, f"Changed Phase 1 file {name}")
    return pd.read_csv(f, sep="\t", keep_default_na=False, dtype=str, usecols=cols)


def roster():
    cols = ["atlas_id","batch","donor_id","patient_id","author_cell_type","assay",
            "counts","genes_detected","is_caf","raw_row"]
    obs = table("atlas/cells.tsv.gz", cols)
    keys = ["batch","donor_id","patient_id"]
    source = table("atlas/timing.tsv")
    status = source[keys+["conservative_discovery","timing","known_m1"]]
    obs = obs.merge(status, how="left", on=keys, validate="m:1", sort=False)
    require(obs.conservative_discovery.isin(["True","False"]).all(), "Unlinked clinical label")
    obs = obs[obs.conservative_discovery=="True"].copy()
    require(obs.timing.eq("treatment-naive").all() and obs.known_m1.eq("False").all()
            and not obs.batch.str.startswith(("qian_","wu_")).any(), "Holdout contamination")
    ambiguous = table("barcodes/cells.tsv.gz", ["atlas_id",*keys,"gsm","status"])
    obs = obs.merge(ambiguous, on=["atlas_id",*keys], how="left", validate="1:1", sort=False)
    require(obs.status.notna().equals(obs.batch.isin(["pal_2021","wang_2024"])), "Barcode mismatch")
    obs["gsm"] = obs.gsm.fillna("")
    obs["ambiguous_specimen"] = obs.status.eq("ambiguous")
    obs["is_caf"] = obs.is_caf.eq("True")
    obs = obs.set_index("atlas_id").drop(columns=["status","timing","known_m1","conservative_discovery"])
    for k in ["counts","genes_detected","raw_row"]:
        obs[k] = obs[k].astype("int64")
    require(obs.raw_row.is_monotonic_increasing and obs.raw_row.is_unique and obs.index.is_unique,
            "Changed order or repeated cell")
    require((len(obs), obs.patient_id.nunique(), obs.is_caf.sum(), obs.ambiguous_specimen.sum())
            == (448116,92,30646,43), "Discovery counts changed")
    return obs


def extract():
    OUT.mkdir(exist_ok=True, parents=True)
    check(RAW/RAW_FILE, manifest(["atlas"])[RAW_FILE],
          json.loads(LOCK.read_text(encoding="utf8"))["files"][RAW_FILE])
    obs = roster()
    mapping = table("crosswalk/atlas_features.tsv.gz")
    selection = mapping.one_to_one.eq("True").to_numpy()
    var = mapping.loc[selection, ["reference_symbol","source_id","hgnc_id"]].set_index("reference_symbol")
    require(var.index.is_unique and var.hgnc_id.is_unique and len(var)==26991, "Ambiguous HGNC symbol")
    source_rows = obs.raw_row.to_numpy()
    dest = OUT/"discovery.h5ad"
    tmp = dest.with_suffix(".partial.h5ad")
    shape = (len(obs),len(var))
    empty = ad.AnnData(X=sparse.csr_matrix(shape, dtype=np.int32), obs=obs.copy(), var=var)
    empty.write_h5ad(tmp)
    with h5py.File(RAW/RAW_FILE) as f, h5py.File(tmp, "r+") as target:
        raw = f["raw/X"]
        names = read_elem(f["obs/index"])
        require(np.array_equal(names[source_rows], obs.index.to_numpy()), "Cell axis drift")
        require(np.array_equal(read_elem(f["raw/var/_index"]),mapping.source_id.to_numpy()),
                "Ensembl feature order drift")
        ptr = raw["indptr"][:].astype(np.int64)
        out = target["X"]
        arrays = ["data","indices"]
        for key in arrays:
            del out[key]
            out.create_dataset(key, shape=(0,), maxshape=(None,), chunks=(262144,), dtype="i4",
                               compression="lzf", shuffle=True)
        total = 0
        for start in range(0,len(obs),4096):
            end = min(len(obs),start+4096)
            rows = source_rows[start:end]
            # Split on row gaps to avoid reading excluded cohorts.
            chunks = []
            for run in np.split(rows, np.flatnonzero(np.diff(rows)!=1)+1):
                i, j = run[0], run[-1]+1
                q = slice(ptr[i],ptr[j])
                block = sparse.csr_matrix((raw["data"][q].astype(np.int32),raw["indices"][q],
                                           ptr[i:j+1]-ptr[i]),shape=(j-i,len(selection)))
                chunks.append(block)
            block = sparse.vstack(chunks,format="csr")
            expected = obs.iloc[start:end]
            require(np.array_equal(block.sum(axis=1).A1, expected.counts.to_numpy())
                    and np.array_equal(np.diff(block.indptr),expected.genes_detected.to_numpy()),
                    "Counts disagree with Phase 1")
            keep = block[:,selection].tocsr()
            keep.sort_indices()
            require(np.diff(keep.indptr).min()>0, "Empty after gene mapping")
            for key in arrays:
                out[key].resize((total+keep.nnz,))
                out[key][total:] = getattr(keep,key)
            out["indptr"][start+1:end+1] = keep.indptr[1:]+total
            total += keep.nnz
            if start % 65536 == 0:
                print("Cells checked",end,flush=True)
        require(total == out["indptr"][-1], "CSR storage failure")
    tmp.replace(dest)
    report = {"cells":len(obs), "genes":len(var), "patients":obs.patient_id.nunique(),
              "entries":int(total), "full_raw_entries":int(obs.genes_detected.sum()),
              "mitochondrial_genes":int(var.index.str.startswith("MT-").sum())}
    (OUT/"input.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report)


if __name__ == "__main__":
    extract()
