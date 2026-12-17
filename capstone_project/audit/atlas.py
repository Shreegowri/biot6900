"""Verify atlas count matrices and the nesting of samples in patient groups."""
from pathlib import Path
import gzip
import hashlib
import json
import re

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.sparse import csr_matrix

RAW = Path("data/raw/atlas")
OUT = Path("data/derived/atlas")
WU = "wu_natgen_2021"
PAL = "pal_2021"
PAIRED = {"pal_Patient 0029-7C", "pal_Patient 0029-9C"}
CAF = {"CAFs (COL11A1+)", "CAFs (PI16+)", "CAFs (DPT+)", "CAFs (CA12+)", "CAFs (LAMP5)"}
KEYS = ["batch", "donor_id", "author_cell_type", "assay", "disease", "sex",
        "grade", "development_stage", "is_primary_data", "observation_joinid"]


def require(value, msg):
    if not value:
        raise ValueError(msg)


def patient_key(study, donor):
    # Two tumors from one person, Pal et al. PMCID PMC8167363.
    key = "pal_Patient 0029" if study == PAL and donor in PAIRED else donor
    return study + "::" + key


def source_links(donors):
    """Only link explicit GEO titles in selected original studies."""
    links = []
    for series in ("GSE248288", "GSE255107", "GSE161529", "GSE148673", "GSE225600"):
        with gzip.open(RAW / (series + "_family.soft.gz"), "rt", errors="replace", encoding="utf8") as f:
            records = re.findall(r"^\^SAMPLE = (GSM\d+)\s+!Sample_title = ([^\r\n]+)", f.read(), re.M)
        for gsm, title in records:
            if series == "GSE248288":
                study, donor = "wang_2024", title.split(",")[0] + "_Tumor"
            elif series == "GSE255107":
                study, donor = "wang_2024", title
            elif series == "GSE161529":
                if "tumour" not in title.lower() or "Patient " not in title or "lymph" in title.lower():
                    continue
                study, donor = PAL, "pal_Patient " + title.split("Patient ")[-1]
            elif series == "GSE148673":
                study, donor = "gao_2021", "gao_" + title
            else:
                match = re.fullmatch(r"PT_(\d+), tumor_sc", title)
                if not match:
                    continue
                candidates = donors.loc[(donors.batch == "liu_2023") &
                                        donors.donor_id.str.endswith("_T" + match[1]), "donor_id"]
                require(len(candidates) == 1, "Ambiguous Liu tumor")
                study, donor = "liu_2023", candidates.iloc[0]
            if donor in donors.loc[donors.batch == study, "donor_id"].values:
                links.append([study, donor, series, gsm, title])
    frame = pd.DataFrame(links, columns=["batch", "donor_id", "series", "gsm", "title"])
    require(frame.gsm.is_unique, "GSM cross-link collision")
    require(set(frame.loc[frame.batch == PAL, "donor_id"]) >= PAIRED, "Missing paired Pal tumors")
    require(set(frame.loc[frame.batch == "wang_2024", "donor_id"]) ==
            set(donors.loc[donors.batch == "wang_2024", "donor_id"]), "Unresolved Wang series")
    frame.to_csv(OUT / "source_links.tsv", sep="\t", index=False)
    return frame.groupby("batch").donor_id.nunique().to_dict()


def count_audit(matrix, expected_shape, block=2048):
    """Validate sparse counts in bounded memory and hash each canonical cell vector."""
    require(matrix.attrs["encoding-type"] == "csr_matrix", "Expected CSR raw counts")
    n, p = expected_shape
    require(tuple(matrix.attrs["shape"]) == expected_shape, "Mismatched observation/feature axes")
    ptr = matrix["indptr"][:].astype(np.int64)
    ind, dat = matrix["indices"], matrix["data"]
    require(len(ptr) == n + 1 and ptr[0] == 0 and np.all(np.diff(ptr) >= 0)
            and ptr[-1] == len(ind) == len(dat), "Invalid CSR offsets")
    hashes = np.empty(n, dtype="S16")
    totals = np.zeros(n, dtype=np.int64)
    detected = np.zeros(n, dtype=np.int64)
    genes = np.zeros(p, dtype=np.int64)
    for start in range(0, n, block):
        end = min(n, start + block)
        lo, hi = ptr[start], ptr[end]
        cols = ind[lo:hi]
        vals = dat[lo:hi]
        require(np.all((cols >= 0) & (cols < p)), "Feature offset outside atlas")
        require(np.all(np.isfinite(vals)) and np.all(vals >= 0) and np.all(vals == np.floor(vals)),
                "Non-integer or invalid raw count")
        piece = csr_matrix((vals.astype("<i8"), cols, ptr[start:end+1] - lo), shape=(end-start, p))
        piece.sort_indices()
        require(piece.has_canonical_format, "Duplicate feature coordinates")
        piece.eliminate_zeros()
        totals[start:end] = piece.sum(axis=1).A1
        detected[start:end] = np.diff(piece.indptr)
        genes += np.bincount(piece.indices, minlength=p)
        ix = memoryview(piece.indices.astype("<i4", copy=False))
        val = memoryview(piece.data.astype("<i8", copy=False))
        for i, (a, b) in enumerate(zip(piece.indptr[:-1], piece.indptr[1:])):
            digest = hashlib.blake2b(ix[a:b], digest_size=16)
            digest.update(val[a:b])
            hashes[start+i] = digest.digest()
    require(totals.min() > 0, "Empty count profile")
    return hashes, totals, detected, genes


def load_view(name, meta):
    with h5py.File(RAW / (name + ".h5ad"), "r") as f:
        cells = read_elem(f["obs"])[KEYS]
        var = read_elem(f["raw/var"])
        require(cells.index.is_unique and cells.observation_joinid.is_unique,
                "Duplicate atlas row or observation_joinid")
        require(not cells[["batch", "donor_id", "author_cell_type"]].isna().any().any(),
                "Missing study, source donor or annotation")
        require(var.index.is_unique and var.index.equals(read_elem(f["var"]).index), "Gene axis mismatch")
        require(f["uns/title"].asstr()[()] == meta["title"], "View metadata mismatch")
        require(len(cells) == meta["cell_count"] and len(var) == meta["feature_count"],
                "Catalog and downloaded dimensions differ")
        digests, totals, detected, genes = count_audit(f["raw/X"], (len(cells), len(var)))
        cells["counts"] = totals
        cells["genes_detected"] = detected
        return cells, var, digests, genes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    catalog = json.loads((RAW / "collection.json").read_bytes())
    views = {v["title"]: v for v in catalog["dataset_versions"]}
    g, features, digests, detection = load_view("global", views["Global Atlas"])
    s, sf, sd, _ = load_view("stromal", views["Stromal Compartment"])
    pos = g.index.get_indexer(s.index)
    require(np.all(pos >= 0) and features.index.equals(sf.index), "Mismatched views")
    require(np.array_equal(digests[pos], sd), "Stromal raw values differ")
    for col in ("donor_id", "batch", "author_cell_type"):
        require(np.array_equal(g[col].to_numpy()[pos], s[col].to_numpy()), f"{col} conflict")
    require(set(g.loc[g.author_cell_type.isin(s.author_cell_type.unique())].index) == set(s.index),
            "Incomplete stromal subset")
    g["is_caf"] = g.author_cell_type.isin(CAF)
    require(set(g.loc[g.is_caf, "author_cell_type"]) == CAF, "CAF definition drift")
    g["is_stromal"] = g.index.isin(s.index)
    g["is_col11a1_state"] = g.author_cell_type == "CAFs (COL11A1+)"
    g["is_pi16_state"] = g.author_cell_type == "CAFs (PI16+)"
    src = g.groupby(["batch","donor_id"], observed=True)
    require(src[["grade","sex","development_stage","disease"]].nunique(dropna=False).max().max() == 1,
            "Inconsistent within-source specimen metadata")
    donors = src.agg(cells=("donor_id","size"), stromal=("is_stromal","sum"),
                     caf=("is_caf","sum"), col11a1=("is_col11a1_state","sum"),
                     pi16=("is_pi16_state","sum"), sex=("sex","first"),
                     age_stage=("development_stage","first"), grade=("grade","first"),
                     disease=("disease","first")).reset_index()
    donors["batch"] = donors.batch.astype(str)
    donors["donor_id"] = donors.donor_id.astype(str)
    donors["patient_id"] = [patient_key(a,b) for a,b in zip(donors.batch, donors.donor_id)]
    donors["role"] = np.select([donors.batch == WU, donors.donor_id == "gao_DCIS1"],
                               ["Wu_holdout", "DCIS_separate"], default="candidate_discovery")
    dup = donors.loc[donors.patient_id.duplicated(False)]
    require(set(dup.donor_id) == PAIRED, "Unexpected patient nesting")
    require(dup.sex.nunique() == dup.age_stage.nunique() == 1, "Pal patient metadata conflict")
    clinical = donors.groupby(["batch","patient_id","role"], as_index=False).agg(
        specimens=("donor_id","size"), cells=("cells","sum"), stromal=("stromal","sum"),
        caf=("caf","sum"), col11a1=("col11a1","sum"), pi16=("pi16","sum"))
    donors.to_csv(OUT / "specimens.tsv", sep="\t", index=False)
    clinical.to_csv(OUT / "patients.tsv", sep="\t", index=False)
    links = source_links(donors)
    features = features[["feature_name"]].rename(columns={"feature_name":"symbol"})
    features["cells_detected"] = detection
    features.to_csv(OUT / "genes.tsv", sep="\t", index_label="ensembl_id")
    g["raw_row"] = np.arange(len(g))
    g["hash128"] = [x.tobytes().hex() for x in digests.view("V16")]
    g["patient_id"] = [patient_key(a,b) for a,b in zip(g.batch,g.donor_id)]
    g.index.name = "atlas_id"
    g.to_csv(OUT / "cells.tsv.gz", sep="\t", compression={"method":"gzip","compresslevel":2,"mtime":0})
    repeated = g[g.hash128.duplicated(keep=False)]
    repeated.to_csv(OUT / "repeated_vectors.tsv", sep="\t")
    roles = {}
    for role, frame in clinical.groupby("role"):
        roles[role] = dict(patient_groups=len(frame), cells=int(frame.cells.sum()), caf=int(frame.caf.sum()),
            patients_with_caf_at_least={str(k):int((frame.caf >= k).sum()) for k in [1,20,50,100]},
            with_both_states=int(((frame.col11a1 > 0)&(frame.pi16 > 0)).sum()))
    result = dict(collection_version=catalog["collection_version_id"], raw_layer="raw/X",
        studies=len(g.batch.unique()), cells=len(g), atlas_labels=len(donors), patient_groups=len(clinical),
        stromal_subset=len(s), caf_cells=int(g.is_caf.sum()), genes=len(features), detected_genes=int((detection>0).sum()),
        nonzero_counts=int(detection.sum()), excess_symbol_rows=int(features.symbol.duplicated().sum()),
        repeated_cell_vectors=len(repeated), repeated_hashes_across_studies=int(
            (repeated.groupby("hash128",observed=True).batch.nunique()>1).sum()),
        batch_cells=g.batch.value_counts().to_dict(), primary_flag_true=int(g.is_primary_data.sum()),
        geo_specimen_title_links=links, role_counts=roles)
    (Path("reports")/"atlas.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
