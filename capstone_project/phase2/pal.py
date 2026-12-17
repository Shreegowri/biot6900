"""Spot-check all 34 Pal primary tumor libraries against original GEO counts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits

from audit.atlas import require
from audit.fetch import check, download

SOURCES = Path("work/phase2_sources/pal")
OUTPUT = Path("work/phase2")
RAW = Path("data/raw/atlas")
LOCK = Path("sources/phase2_pal.json")
FEATURES = "GSE161529_features.tsv.gz"


def verify(online):
    original = json.loads(Path("sources/inputs.lock.json").read_text(encoding="utf8"))["files"]
    items = json.loads(LOCK.read_text(encoding="utf8"))
    with gzip.open(RAW / "GSE161529_family.soft.gz", "rt", encoding="utf8") as f:
        urls = {u.replace("ftp://", "https://") for u in
                re.findall(r"^!(?:Sample|Series)_supplementary_file[^=]*= (ftp://\S+)", f.read(), re.M)}
    matrices = {}
    require(len(items) == 35 and len(set(x["file"] for x in items)) == 35, "Pal lock size")
    for item in items:
        name = item["file"]
        url = item["url"]
        require(name == Path(name).name and url.endswith("/" + name)
                and url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/") and url in urls, "Pal source URL")
        path = SOURCES / name
        expected = {k: item[k] for k in ("url", "bytes", "sha256")}
        if online and not path.is_file():
            download(path, {"url": url}, expected)
        check(path, {"url": url}, expected)
        if name == FEATURES:
            continue
        gsm = name.split("_")[0]
        require(re.fullmatch(r"GSM4909\d{3}", gsm) and gsm not in matrices
                and name.endswith("matrix.mtx.gz"), "Unknown or repeated Pal accession")
        barcode = name.removesuffix("matrix.mtx.gz") + "barcodes.tsv.gz"
        expected = original["atlas/" + barcode]
        check(RAW / barcode, {"url": expected["url"]}, expected)
        matrices[gsm] = path, RAW / barcode
    require(len(matrices) == 34, "Missing Pal matrix")
    return matrices


def choose(cells):
    """Use at most 64 original CAF and 64 other rows per specimen, in hash order."""
    unique = cells[(cells.batch == "pal_2021") & cells.status.eq("unique")].copy()
    require(unique.atlas_id.is_unique and not unique.duplicated(["gsm", "barcode"]).any()
            and unique.series.eq("GSE161529").all() and unique.n_candidates.eq(1).all(),
            "Duplicate or unassigned cell in Pal sampling frame")
    require(unique.is_caf.isin([True, False]).all(), "Invalid CAF flag")
    unique["order"] = [hashlib.sha256(("pal-v1|" + s).encode()).digest() for s in unique.atlas_id]
    return unique.sort_values("order").groupby(["gsm", "is_caf"]).head(64).drop(columns="order")


def match_features(source, atlas):
    """Exact Ensembl keys, reporting exact symbol agreement separately."""
    require(source.ensembl_id.is_unique and atlas.ensembl_id.is_unique, "Repeated Ensembl ID")
    joined = source.reset_index(names="source_row").merge(
        atlas.reset_index(names="atlas_row"), on="ensembl_id", suffixes=("_source", "_atlas"),
        validate="one_to_one")
    joined["same_symbol"] = joined.symbol_source.eq(joined.symbol_atlas)
    require(joined.same_symbol.any(), "No joint feature keys")
    return joined


def load_source(matrix_file, barcode_file, sample, genes):
    with gzip.open(barcode_file, "rt", encoding="ascii") as stream:
        ids = pd.Index(stream.read().splitlines())
    require(ids.is_unique, "GSM barcode collision")
    indices = ids.get_indexer(sample.barcode)
    require((indices >= 0).all(), "Missing source barcode")
    matrix = mmread(matrix_file)
    require(matrix.shape == (genes, len(ids)), "Unexpected matrix axes")
    require(matrix.dtype.kind in "iu" and np.all(matrix.data > 0), "Expected positive integer coordinates")
    # Retain only sampled columns of this large coordinate matrix.
    columns = np.full(matrix.shape[1], -1, dtype=int)
    columns[indices] = np.arange(len(indices))
    selected = columns[matrix.col]
    take = selected >= 0
    result = np.zeros((len(sample), genes), dtype=np.int64)
    result[selected[take], matrix.row[take]] = matrix.data[take]
    require(np.count_nonzero(result) == take.sum(), "Repeated source coordinate")
    return result


def raw_rows(data, ptr, rows):
    output = np.zeros((len(rows), data.attrs["shape"][1]), dtype=np.int64)
    indices, values = data["indices"], data["data"]
    for i, row in enumerate(rows):
        part = slice(ptr[row], ptr[row + 1])
        amount = values[part]
        require((amount == np.floor(amount)).all() and (amount >= 0).all(), "Non-count atlas data")
        output[i, indices[part]] = amount
    return output


def compare(source, atlas, shared):
    a = source[:, shared.source_row.to_numpy()]
    b = atlas[:, shared.atlas_row.to_numpy()]
    require(a.shape == b.shape and (a.sum(axis=1) > 0).all(), "Empty or unmatched source axis")
    mismatch = a != b
    exact = shared.same_symbol.to_numpy()
    union = (a > 0) | (b > 0)
    metrics = dict(ensembl_nonzero_union=union.sum(axis=1),
                   ensembl_differences=mismatch.sum(axis=1),
                   joint_nonzero_union=union[:, exact].sum(axis=1),
                   joint_differences=mismatch[:, exact].sum(axis=1),
                   joint_umi_source=a[:, exact].sum(axis=1), joint_umi_atlas=b[:, exact].sum(axis=1))
    return metrics, mismatch.sum(axis=0), union.sum(axis=0)


def main(online=False):
    matrices = verify(online)
    source = pd.read_csv(SOURCES / FEATURES, header=None, sep="\t", keep_default_na=False,
                         names=["ensembl_id", "symbol", "kind"])
    require(source.kind.eq("Gene Expression").all(), "Unexpected modality")
    sample = choose(pd.read_csv("data/derived/barcodes/cells.tsv.gz", sep="\t", keep_default_na=False))
    require(set(sample.gsm) == set(matrices) and sample.patient_id.nunique() == 32, "Missing Pal source")
    tables = []
    with h5py.File(RAW / "global.h5ad", "r") as raw, threadpool_limits(limits=2):
        var = read_elem(raw["raw/var"])
        atlas = pd.DataFrame({"ensembl_id": var.index, "symbol": var.feature_name.astype(str).to_numpy()})
        shared = match_features(source[["ensembl_id", "symbol"]], atlas)
        shared["differences"] = 0
        shared["nonzero_union"] = 0
        shared["source_umi"] = 0
        shared["atlas_umi"] = 0
        obs = read_elem(raw["obs"])[["batch", "donor_id"]]
        require(obs.index.is_unique, "Duplicate atlas ID")
        ptr = raw["raw/X/indptr"][:]
        for gsm, frame in sample.groupby("gsm"):
            rows = obs.index.get_indexer(frame.atlas_id)
            require(frame.patient_id.nunique() == 1 and frame.donor_id.nunique() == 1
                    and (rows >= 0).all() and obs.iloc[rows].batch.eq("pal_2021").all()
                    and np.array_equal(obs.iloc[rows].donor_id.to_numpy(), frame.donor_id.to_numpy()),
                    "Pal study or donor mismatch")
            original = load_source(*matrices[gsm], frame, len(source))
            observed = raw_rows(raw["raw/X"], ptr, rows)
            metrics, differences, union = compare(original, observed, shared)
            shared["differences"] += differences
            shared["nonzero_union"] += union
            shared["source_umi"] += original.sum(axis=0)[shared.source_row.to_numpy()]
            shared["atlas_umi"] += observed.sum(axis=0)[shared.atlas_row.to_numpy()]
            summary = frame[["gsm", "barcode", "atlas_id", "patient_id", "donor_id", "is_caf"]].copy()
            tables.append(summary.assign(**metrics))
            print(gsm, len(rows), int(metrics["joint_differences"].sum()), "joint-key discrepancies", flush=True)

    cells = pd.concat(tables, ignore_index=True)
    groups = cells.groupby(["gsm", "patient_id", "donor_id"], as_index=False)
    specimens = groups.agg(cells=("atlas_id", "size"), caf=("is_caf", "sum"),
                           **{col: (col, "sum") for col in metrics})
    result = dict(cells=len(cells), caf=int(cells.is_caf.sum()), patients=cells.patient_id.nunique(),
                  specimens=len(specimens), source_genes=len(source), atlas_genes=len(atlas),
                  ensembl_genes=len(shared), joint_genes=int(shared.same_symbol.sum()),
                  joint_genes_detected=int((shared.same_symbol & shared.nonzero_union.gt(0)).sum()),
                  mismatching_joint_genes=int((shared.same_symbol & shared.differences.gt(0)).sum()),
                  mismatching_joint_cells=int(cells.joint_differences.gt(0).sum()),
                  mismatching_ensembl_genes=int(shared.differences.gt(0).sum()),
                  **{col: int(cells[col].sum()) for col in metrics})
    for table, label in [(cells, "cells"), (specimens, "samples"), (shared, "genes")]:
        table.to_csv(OUTPUT / f"pal_{label}.tsv", sep="\t", index=False, lineterminator="\n")
    (OUTPUT / "pal.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download any absent locked GEO files first.")
    main(parser.parse_args().fetch)
