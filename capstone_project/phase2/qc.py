"""Discovery-only cell quality and marker support audit. No model or outcome inputs."""
from pathlib import Path
import json

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.sparse import csr_matrix

OUT = Path("work/phase2")
PANELS = {
    "fibroblast": ("DCN", "LUM", "PDGFRA", "PDPN", "MFAP4", "FBLN1"),
    "epithelial": ("EPCAM", "KRT8", "KRT18", "KRT19", "KRT14", "KRT5"),
    "endothelial": ("PECAM1", "VWF", "CLDN5", "EMCN", "KDR", "ESAM"),
    "immune": ("PTPRC", "CD3D", "MS4A1", "TYROBP", "LST1", "CD79A"),
    "mural": ("RGS5", "CSPG4", "KCNJ8", "ABCC9", "NOTCH3", "MCAM"),
    "contractile": ("ACTA2", "TAGLN", "MYL9", "CNN1", "CALD1", "TPM2"),
}
MITO = ("MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ND4L", "MT-ND5", "MT-ND6",
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-CYB", "MT-ATP6", "MT-ATP8")
FORBIDDEN = {
    "FAP", "LRRC15", "PI16", "COL11A1", "DPT", "CA12", "LAMP5",
    "CD34", "CFD", "POSTN", "MMP11", "CTHRC1", "ASPN", "DPP4", "APOD", "PDK4",
    "COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2", "THBS2", "COL10A1", "INHBA", "COMP",
}
LINEAGES = [p for p in PANELS if p != "contractile"]
FIELDS = ["batch", "donor_id", "patient_id", "gsm", "author_cell_type", "is_caf",
          "counts", "genes_detected", "ambiguous_specimen"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def annotation(label):
    """Broad source groups. Distinguish author myofibroblasts and perivascular cells."""
    if label.startswith("CAFs ("):
        return "CAF"
    if label.startswith("epi_"):
        return "Epithelial"
    if label.startswith("Endo "):
        return "Endothelial"
    if label in {"Myofibroblast", "Prolif Stromal"}:
        return label
    if label in {"PCs (ECM)", "VSMC"}:
        return "Mural"
    if label.startswith(("B_", "CD4_", "CD8_", "Mac", "Plasma_", "T_", "NK", "cDC")) or label in {"Mast", "mDC", "pDC"}:
        return "Immune"
    raise ValueError(f"Unknown cell annotation {label!r}")


def extract(path, block=2048):
    """Read only one CSR row block at a time and retain aggregate panel metrics."""
    panels = {**PANELS, "mito": MITO}
    markers = [s for genes in panels.values() for s in genes]
    check(not (set(markers) & FORBIDDEN) and len(set(markers)) == len(markers), "Marker leakage")
    with h5py.File(path, "r") as h:
        obs = read_elem(h["obs"])[FIELDS].copy()
        obs.index.name = "atlas_id"
        obs = obs.reset_index()
        check(obs.atlas_id.is_unique and obs.atlas_id.notna().all(), "Invalid atlas ID")
        check(not obs.batch.astype(str).str.contains("wu", case=False).any(), "Wu is held out")
        var = read_elem(h["var"]).index
        check(var.is_unique, "Nonunique HGNC symbols")
        missing = sorted(set(markers) - set(var))
        check(not missing, f"Missing QC markers {missing}")
        ix = var.get_indexer(markers)
        x = h["X"]
        n = len(obs)
        check(x.attrs["encoding-type"] == "csr_matrix" and tuple(x.attrs["shape"]) == (n, len(var)),
              "Expected sparse counts aligned to observation and gene axes")
        ptr = x["indptr"][:].astype(np.int64)
        sums = np.zeros(n, dtype=np.int64)
        values = np.zeros((n, len(markers)), dtype=np.int32)
        for i in range(0, n, block):
            j = min(n, i + block)
            lo, hi = ptr[i], ptr[j]
            counts = x["data"][lo:hi]
            check(np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all(),
                  "Expected nonnegative integer counts")
            chunk = csr_matrix((counts, x["indices"][lo:hi], ptr[i:j + 1] - lo), shape=(j-i, len(var)))
            check(chunk.has_canonical_format, "Unsorted or duplicated sparse coordinates")
            sums[i:j] = chunk.sum(axis=1, dtype=np.int64).A1
            values[i:j] = chunk[:, ix].toarray()
    check(((sums > 0) & (sums <= obs.counts.to_numpy())).all(), "Impossible mapped count totals")
    obs["mapped_fraction"] = sums / obs.counts
    offset = 0
    for name, genes in panels.items():
        group = values[:, offset:offset+len(genes)]
        obs[name + "_umi"] = group.sum(axis=1)
        obs[name + "_detected"] = (group > 0).sum(axis=1)
        offset += len(genes)
    return obs


def median_scale(values, key, floor):
    center = values.groupby(key, observed=True).transform("median")
    mad = (values - center).abs().groupby(key, observed=True).transform("median")
    return center, (1.4826 * mad).clip(lower=floor)


def classify(obs):
    """Apply prespecified sample-specific screens and mark two CAF sensitivity sets."""
    d = obs.copy()
    check(d.is_caf.dtype == bool and d.ambiguous_specimen.dtype == bool, "Expected Boolean source flags")
    check(d[["batch", "patient_id", "donor_id", "author_cell_type"]].notna().all().all(),
          "Missing source assignment")
    d["annotation"] = d.author_cell_type.astype(str).map(annotation)
    check(d.annotation.eq("CAF").equals(d.is_caf), "Inconsistent source CAF definition")
    gsm = d.gsm.astype("string").fillna("")
    origin = gsm.where(gsm.ne(""), d.donor_id.astype("string"))
    origin = origin.mask(d.ambiguous_specimen, "ambiguous_" + d.donor_id.astype("string"))
    key = d.batch.astype("string") + "::" + origin
    d["qc_sample"] = key
    check(d.groupby("qc_sample").patient_id.nunique().eq(1).all(), "Patient collision within sample")
    d["mito_fraction"] = d.mito_umi / d.counts
    center, scale = median_scale(d.mito_fraction, key, 0)
    d["mito_max"] = (center + 4 * scale).clip(0.10, 0.25)
    d["mito_observed"] = d.mito_umi.groupby(key).transform("max").gt(0)
    d["high_mito"] = d.mito_observed & d.mito_fraction.gt(d.mito_max)
    for col, floor in [("counts", 300), ("genes_detected", 200)]:
        log = np.log1p(d[col].astype(float))
        center, scale = median_scale(log, key, 0.1)
        d[col + "_min"] = np.expm1(center - 4 * scale).clip(lower=floor)
        d[col + "_max"] = np.expm1(center + 4 * scale)
    d["low_complexity"] = d.counts.lt(d.counts_min) | d.genes_detected.lt(d.genes_detected_min)
    d["high_complexity"] = d.counts.gt(d.counts_max) & d.genes_detected.gt(d.genes_detected_max)
    for name in PANELS:
        d[name + "_strong"] = d[name + "_detected"].ge(2) & d[name + "_umi"].ge(5)
    evidence = d[[name + "_strong" for name in LINEAGES]].copy()
    evidence.columns = LINEAGES
    d["mixed_lineage"] = evidence.sum(axis=1).ge(2)
    d["marker_call"] = np.select([d.mixed_lineage, *[evidence[k] for k in LINEAGES]],
                                 ["mixed", *LINEAGES], default="weak")
    d["competing_lineage"] = evidence.drop(columns="fibroblast").any(axis=1)
    d["doublet_proxy"] = d.high_complexity | d.mixed_lineage
    d["qc_pass"] = ~(d.ambiguous_specimen | d.low_complexity | d.high_mito | d.doublet_proxy)
    d["selected_caf"] = d.qc_pass & d.is_caf & ~d.competing_lineage
    d["supported_caf"] = d.selected_caf & d.fibroblast_strong
    d["extra_myofibroblast"] = (d.qc_pass & d.annotation.eq("Myofibroblast") &
                              d.fibroblast_strong & ~d.competing_lineage)
    d["expanded_caf"] = d.selected_caf | d.extra_myofibroblast
    return d


def aggregate(d, columns):
    metrics = ["is_caf", "ambiguous_specimen", "low_complexity", "high_mito", "high_complexity",
               "mixed_lineage", "doublet_proxy", "competing_lineage", "qc_pass", "selected_caf",
               "supported_caf", "extra_myofibroblast", "expanded_caf"] + [k + "_strong" for k in PANELS]
    return d.groupby(columns, observed=True, sort=True).agg(
        cells=("atlas_id", "size"), median_counts=("counts", "median"),
        median_genes=("genes_detected", "median"), median_mapped_fraction=("mapped_fraction", "median"),
        median_mito_fraction=("mito_fraction", "median"), mito_positive=("mito_umi", lambda s: int(s.gt(0).sum())),
        mito_genes_max=("mito_detected", "max"), **{k: (k, "sum") for k in metrics}).reset_index()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d = classify(extract(OUT / "discovery.h5ad"))
    check(d.selected_caf.any() and d.selected_caf.le(d.qc_pass & d.is_caf).all(),
          "Invalid CAF selection")
    check(np.isfinite(d.select_dtypes(include="number")).all().all(), "Invalid QC metrics")
    d.to_csv(OUT / "qc.tsv.gz", sep="\t", index=False, lineterminator="\n", float_format="%.10g",
             compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
    print(f"Wrote QC for {len(d)} cells, {d.selected_caf.sum()} selected CAFs", flush=True)
    groups = {"study": ["batch"], "patient": ["batch", "patient_id"],
              "sample": ["batch", "patient_id", "donor_id", "qc_sample"],
              "lineage": ["batch", "annotation"], "celltype": ["batch", "author_cell_type"]}
    for name, columns in groups.items():
        frame = aggregate(d, columns)
        check(frame.cells.sum() == len(d) and frame.selected_caf.sum() == d.selected_caf.sum(),
              "Lost rows in aggregation")
        frame.to_csv(OUT / f"qc_by_{name}.tsv", sep="\t", index=False, lineterminator="\n")
    cross = d.groupby(["batch", "annotation", "marker_call"], observed=True).size().reset_index(name="cells")
    cross.to_csv(OUT / "qc_marker_agreement.tsv", sep="\t", index=False, lineterminator="\n")
    sample = d.groupby("qc_sample").first()
    cutoffs = [s for s in d if s.endswith(("_min", "_max"))] + ["mito_observed"]
    sample[cutoffs].to_csv(OUT / "qc_cutoffs.tsv", sep="\t", lineterminator="\n")
    result = {
        "panels": PANELS, "mitochondrial_genes": MITO,
        "missing_mito_samples": sorted(sample.index[~sample.mito_observed].tolist()),
        "n_samples_including_ambiguous_groups": len(sample),
        "patients": int(d.patient_id.nunique()), "by_group": {},
        "counts": {key: int(d[key].sum()) for key in d.select_dtypes(include="bool")},
        "cells": len(d), "selected_caf": int(d.selected_caf.sum()),
    }
    for key in ["is_caf", "selected_caf", "supported_caf", "expanded_caf"]:
        n = d.groupby("patient_id", observed=True)[key].sum()
        result["by_group"][key] = {"cells": int(n.sum()), "patients_by_minimum_cells":
                                   {str(k): int((n >= k).sum()) for k in [1, 10, 20, 30, 50, 100]}}
    (OUT / "qc.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
