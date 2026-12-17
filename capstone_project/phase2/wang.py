"""Recheck Wang count coordinates against deposited GEO matrices. Offline by default."""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread

from audit.fetch import LOCK, RAW, check, download, manifest
from phase2.input import OUT, table

BASE = Path("work/phase2_sources")
SOURCES = Path("sources/phase2_wang.json")
GSMS = {"GSM7910992", *[f"GSM80642{i}" for i in range(19, 30)]}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sources(fetch):
    """Only retrieve companions of the already locked GEO barcode files."""
    expected = json.loads(SOURCES.read_text(encoding="utf8"))
    phase1 = json.loads(LOCK.read_text(encoding="utf8"))["files"]
    paths = {}
    checked = set()
    for key, src in manifest(["atlas"]).items():
        gsm = Path(key).name.split("_")[0]
        if gsm not in GSMS or not key.endswith("_barcodes.tsv.gz"):
            continue
        require(gsm not in paths, "More than one barcode file per GSM")
        check(RAW / key, src, phase1[key])
        paths[gsm] = [RAW / key]
        for ext in ["features.tsv.gz", "matrix.mtx.gz"]:
            url = src["url"].removesuffix("barcodes.tsv.gz") + ext
            name = url.rsplit("/", 1)[-1]
            item = expected[name]
            dst = BASE / name
            require(item["url"] == url and dst.resolve().is_relative_to(BASE.resolve()),
                    "Invalid Wang source")
            if not dst.exists() and fetch:
                print("Fetching", name, flush=True)
                download(dst, item, item)
            if not dst.is_file():
                raise FileNotFoundError(f"{name} missing. Run python -m phase2.wang --fetch")
            check(dst, item, item)
            paths[gsm].append(dst)
            checked.add(name)
    require(checked == set(expected) and set(paths) == GSMS, "Unexpected source manifest")
    return paths


def stable_features(features):
    """Keep unique human Ensembl RNA IDs. Do not coerce alternative loci to a parent ID."""
    ids = features.iloc[:, 0].str.extract(r"^(ENSG\d{11})(?:\.\d+)?$", expand=False)
    ids = ids.where(features.iloc[:, 2].eq("Gene Expression"))
    return ids[ids.notna() & ~ids.duplicated(keep=False)]


def read_source(paths, codes):
    """Use both axes from the same GSM. Exclude antibody rows before comparison."""
    barcodes, features, matrix = paths
    bc = pd.Index(pd.read_csv(barcodes, header=None, dtype=str, keep_default_na=False)[0])
    features = pd.read_csv(features, sep="\t", header=None, dtype=str, keep_default_na=False)
    require(features.shape[1] == 3 and bc.is_unique and codes.is_unique, "Invalid source axes")
    ix = bc.get_indexer(codes)
    require((ix >= 0).all(), "Missing barcode in source GSM")
    counts = mmread(matrix)
    require(counts.shape == (len(features), len(bc)), "Source axis mismatch")
    require(np.issubdtype(counts.dtype, np.integer) and (counts.data > 0).all(),
            "Expected positive sparse integer entries")
    cells = counts.T.tocsr()
    require(cells.nnz == counts.nnz, "Duplicate coordinates in source")
    return cells[ix], features


def compare(gsm, atlas, var, source, features, top_n=20):
    """Measure shared-ID agreement and test exact vector equality under other IDs."""
    ids = stable_features(features)
    axis = pd.Index(var.source_id)
    require(axis.is_unique and var.index.is_unique and len(var) == atlas.shape[1], "Bad atlas axis")
    ids = ids[ids.isin(axis)]
    require(len(ids) > 0 and source.shape[0] == atlas.shape[0], "No aligned comparison")
    x = atlas[:, axis.get_indexer(ids)]
    y = source[:, ids.index.to_numpy()]
    denominator = x.maximum(y).sum(axis=1).A1
    require((denominator > 0).all(), "Empty shared expression in at least one cell")
    overlap = x.minimum(y).sum(axis=1).A1 / denominator
    exact = np.asarray((x != y).getnnz(axis=0)).ravel() == 0
    total = y.sum(axis=0).A1
    abundant = np.argsort(-total, kind="stable")[:top_n]
    atlas_totals = atlas.sum(axis=0).A1
    examples = []
    for i in abundant:
        vector = y[:, i].toarray().ravel()
        n_positive = int(np.count_nonzero(vector))
        require(n_positive >= min(20, len(vector)), "Top gene too sparse for vector match")
        # A shared total is a screening shortcut only. Confirm every value in cell order.
        candidates = np.flatnonzero(atlas_totals == total[i])
        matches = [j for j in candidates if np.array_equal(vector, atlas[:, j].toarray().ravel())]
        ident = ids.iloc[i]
        unique = len(matches) == 1
        examples.append({
            "gsm": gsm, "source_id": ident, "source_symbol": features.iloc[ids.index[i], 1],
            "cells": len(vector), "source_positive_cells": n_positive, "source_total": int(total[i]),
            "same_id_exact": bool(exact[i]), "n_exact_atlas_columns": len(matches),
            "matched_id": axis[matches[0]] if unique else "",
            "matched_symbol": var.index[matches[0]] if unique else "",
            "unique_different_id": bool(unique and not exact[i]),
        })
    summary = {
        "gsm": gsm, "cells": len(overlap), "features": len(features),
        "rna_features": int(features[2].eq("Gene Expression").sum()),
        "shared_ids": len(ids), "expressed_source_ids": int((total > 0).sum()),
        "exact_expressed_ids": int((exact & (total > 0)).sum()),
        "median_count_overlap": float(np.median(overlap)),
        "q25_count_overlap": float(np.quantile(overlap, .25)),
        "q75_count_overlap": float(np.quantile(overlap, .75)),
        "top_same_id": sum(row["same_id_exact"] for row in examples),
        "top_other_id": sum(row["unique_different_id"] for row in examples),
    }
    return summary, examples


def audit(a, inputs):
    fields = ["atlas_id", "batch", "donor_id", "patient_id", "gsm"]
    bc = table("barcodes/cells.tsv.gz", fields + ["barcode", "series", "status"])
    qc = pd.read_csv(OUT / "qc.tsv.gz", sep="\t", usecols=fields + ["selected_caf"],
                     keep_default_na=False)
    obs = a.obs.loc[a.obs.batch.eq("wang_2024"), fields[1:]].reset_index(names="atlas_id")
    d = obs.merge(bc, on=fields, how="left", validate="1:1").merge(
        qc, on=fields, how="left", validate="1:1")
    require(len(d) == 26888 and d.patient_id.nunique() == 11 and set(d.gsm) == GSMS and
            d.status.eq("unique").all() and not d.duplicated(["gsm", "barcode"]).any() and
            d.selected_caf.dtype == bool, "Incomplete or ambiguous source crosswalk")
    summaries, examples = [], []
    for gsm, group in d.groupby("gsm", observed=True, sort=True):
        require(group.donor_id.nunique() == group.series.nunique() == 1, "Multiple donors in a GSM")
        source, features = read_source(inputs[gsm], group.barcode)
        cells = group.atlas_id.to_numpy()
        block = a[cells, :]
        require(np.array_equal(block.obs_names, cells), "Atlas row mismatch")
        row, hits = compare(gsm, block.X, a.var, source, features)
        row.update(series=group.series.iloc[0], donor_id=group.donor_id.iloc[0],
                   selected_caf=int(group.selected_caf.sum()))
        summaries.append(row)
        examples.extend(hits)
        print(gsm, row["donor_id"], round(row["median_count_overlap"], 4),
              row["top_same_id"], row["top_other_id"], flush=True)
    return pd.DataFrame(summaries), pd.DataFrame(examples)


def main(fetch=False):
    inputs = sources(fetch)
    a = ad.read_h5ad(OUT / "discovery.h5ad", backed="r")
    try:
        samples, hits = audit(a, inputs)
    finally:
        a.file.close()
    samples.to_csv(OUT / "wang_samples.tsv", sep="\t", index=False, lineterminator="\n")
    hits.to_csv(OUT / "wang_examples.tsv", sep="\t", index=False, lineterminator="\n")
    report = {
        "cells": int(samples.cells.sum()), "author_donors": int(samples.donor_id.nunique()),
        "selected_caf": int(samples.selected_caf.sum()), "sample_count": len(samples),
        "samples_with_top_gene_mismatch": samples.loc[samples.top_other_id.gt(0), "gsm"].tolist(),
        "top_genes_tested": len(hits), "unique_other_id_matches": int(hits.unique_different_id.sum()),
        "decision": "Quarantine all Wang libraries. Do not relabel or reassign gene vectors."
    }
    (OUT / "wang.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing Wang GEO features and matrices")
    main(parser.parse_args().fetch)
