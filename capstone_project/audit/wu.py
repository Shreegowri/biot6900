"""Audit the deposited Wu tumor matrices without joining assays by row order."""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/wu"
OUT = ROOT / "data/derived/wu"
SC = "GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
BULK = "GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz"
COORDS = ["spot_barcode", "in_tissue", "array_row", "array_col",
          "pxl_row_in_fullres", "pxl_col_in_fullres"]
# The source paper (Fig. 6 text) explicitly names the four shared tumors.
# Preserve both strings. This exception is only for cohort overlap accounting.
SHARED = {"CID4465": "CID4465", "CID44971": "CID44971",
          "CID4535": "CID4535", "CID4290": "CID4290A"}
ADDITIONAL = {"1142243F", "1160920F"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_keys(values, name):
    ids = pd.Index(values)
    check(not ids.hasnans and ids.is_unique and len(ids) > 0, f"Empty or duplicated {name}")
    check(all(s and s == s.strip() for s in ids), f"Missing or padded {name}")
    return ids


def counts(stream, block_bytes=8 * 1024 * 1024):
    """Audit a column-sorted Matrix Market member in bounded memory, in one pass."""
    check(stream.readline().split() == b"%%MatrixMarket matrix coordinate integer general".split(),
          "Expected an integer coordinate matrix")
    dimensions = stream.readline()
    while dimensions.startswith(b"%"):
        dimensions = stream.readline()
    rows, cols, expected = map(int, dimensions.split())
    check(min(rows, cols, expected) > 0, "Empty matrix")
    totals = np.zeros(cols, dtype=np.int64)
    detected = np.zeros(cols, dtype=np.int64)
    nonzero_by_gene = np.zeros(rows, dtype=np.int64)
    seen, last = 0, -1
    while chunk := stream.read(block_bytes):
        if not chunk.endswith(b"\n"):
            chunk += stream.readline()
        if not chunk.endswith(b"\n"):
            chunk += b"\n"
        # The deposited files use exactly one ASCII space between integers.
        # Force integer parsing and reject incomplete lines or stray columns.
        triples = pd.read_csv(io.BytesIO(chunk), header=None, sep=" ", dtype="int64",
                              quoting=csv.QUOTE_NONE).to_numpy()
        check(triples.shape == (chunk.count(b"\n"), 3), "Malformed coordinate records")
        gene, obs, value = triples.T
        check(gene.min() >= 1 and gene.max() <= rows and obs.min() >= 1
              and obs.max() <= cols and value.min() > 0 and value.max() <= 2**31 - 1,
              "Out-of-range matrix index or nonpositive count")
        ordered = (obs - 1) * rows + gene
        check(ordered[0] > last and (ordered[1:] > ordered[:-1]).all(),
              "Duplicate or unsorted matrix coordinate")
        last = ordered[-1]
        seen += len(value)
        detected += np.bincount(obs, minlength=cols + 1)[1:]
        # Below 2**53 per chunk, so integer totals are exact in float64.
        check(len(value) * int(value.max()) < 2**53, "Potential precision loss in totals")
        totals += np.bincount(obs, weights=value, minlength=cols + 1)[1:].astype(np.int64)
        nonzero_by_gene += np.bincount(gene, minlength=rows + 1)[1:]
    check(seen == expected, "Matrix size disagrees with header")
    check((totals > 0).all(), "Matrix has empty columns")
    return totals, detected, nonzero_by_gene


def read_ids(f, label):
    ids = f.read().decode("utf-8").splitlines()
    check(all("\t" not in s for s in ids), f"Expected a single column of {label}")
    return check_keys(ids, label)


def match_columns(barcodes, meta, matrix):
    """Keyed alignment using complete sample-prefixed IDs or within-section barcodes."""
    keys = check_keys(barcodes, "matrix column identifiers")
    check_keys(meta.index, "annotation identifiers")
    check(set(keys) == set(meta.index), "Matrix and metadata barcodes differ")
    totals, detected, _ = matrix
    check(len(keys) == len(totals) == len(detected), "Wrong number of matrix columns")
    aligned = meta.loc[keys].copy()
    aligned["matrix_column"] = np.arange(1, len(keys) + 1)
    aligned["matrix_counts"] = totals
    aligned["matrix_features"] = detected
    aligned["matches_nCount"] = aligned["nCount_RNA"] == totals
    aligned["matches_nFeature"] = aligned["nFeature_RNA"] == detected
    return aligned


def read_sc(raw):
    contents = {}
    with tarfile.open(raw / SC, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name
            check(name not in contents, f"Duplicate file in single-cell archive {name}")
            f = tar.extractfile(member)
            if name == "count_matrix_sparse.mtx":
                contents[name] = counts(f)
            elif name == "metadata.csv":
                contents[name] = pd.read_csv(io.BytesIO(f.read()), index_col=0, keep_default_na=False)
            elif name in ("count_matrix_genes.tsv", "count_matrix_barcodes.tsv"):
                contents[name] = read_ids(f, name)
            else:
                raise ValueError(f"Unexpected file {member.name}")
    matrix = contents["count_matrix_sparse.mtx"]
    genes = contents["count_matrix_genes.tsv"]
    check(len(genes) == len(matrix[2]), "Wrong number of scRNA gene IDs")
    cells = match_columns(contents["count_matrix_barcodes.tsv"], contents["metadata.csv"], matrix)
    cells.index.name = "cell_id"
    cells = cells.reset_index().rename(columns={"orig.ident": "sample_id"})
    cells["barcode"] = cells.cell_id.str.split("_", n=1).str[-1]
    check((cells.cell_id == cells.sample_id + "_" + cells.barcode).all(), "Unmatched cell/sample prefix")
    check(not cells.duplicated(["sample_id", "barcode"]).any(), "Repeated barcode within sample")
    check(cells.groupby("sample_id").subtype.nunique().eq(1).all(), "Inconsistent subtype per tumor")
    return cells, pd.DataFrame({"symbol": genes, "sc_detected_cells": matrix[2]})


def read_bulk(raw):
    # Despite the extension, this is a gzipped tar with one TSV member.
    with tarfile.open(raw / BULK, "r:gz") as tar:
        members = [m for m in tar if m.isfile()]
        check([m.name for m in members] == [BULK[:-3]], "Unexpected bulk archive")
        buf = io.BytesIO(tar.extractfile(members[0]).read())
    header = buf.readline().decode().rstrip("\r\n").split("\t")
    check(header[0] == "Genes", "Unknown bulk feature column")
    check_keys(header[1:], "bulk sample headers")  # before pandas repairs duplicates
    buf.seek(0)
    bulk = pd.read_csv(buf, sep="\t", index_col=0, keep_default_na=False, float_precision="round_trip")
    check_keys(bulk.index, "bulk gene IDs")
    vals = bulk.to_numpy(dtype=float)
    check(np.isfinite(vals).all() and vals.min() >= 0 and (vals.sum(axis=0) > 0).all(),
          "Invalid or empty bulk measurements")
    return bulk


def geo_samples(raw):
    with gzip.open(raw / "GSE176078_family.soft.gz", "rt", encoding="utf-8") as f:
        text = f.read()
    check("^SERIES = GSE176078\n" in text, "Wrong GEO series")
    rows = []
    for block in text.split("^SAMPLE = ")[1:]:
        def field(key):
            found = [s[len(key):] for s in block.splitlines() if s.startswith(key)]
            check(len(found) == 1, f"Expected one {key} field per GEO accession")
            return found[0]
        gsm = block.splitlines()[0]
        check(gsm == field("!Sample_geo_accession = "), "GEO accession mismatch")
        rows.append({"gsm": gsm, "sample_id": field("!Sample_title = "),
                     "biosample": field("!Sample_relation = BioSample: ").split("/")[-1],
                     "geo_subtype": field("!Sample_characteristics_ch1 = clinical_subtype: "),
                     "geo_tissue": field("!Sample_characteristics_ch1 = tissue: ")})
    frame = pd.DataFrame(rows)
    for key in ["gsm", "sample_id", "biosample"]:
        check_keys(frame[key], key)
    return frame


def clinical_samples(raw):
    book = raw / "41588_2021_911_MOESM4_ESM.xlsx"
    with pd.ExcelFile(book, engine="openpyxl") as workbook:
        cases = workbook.parse("Supplementary Table 1", header=3, dtype=str, keep_default_na=False)
        types = workbook.parse("Supplementary Table 3", header=3, dtype=str, keep_default_na=False)
    # Restrict to explicitly listed correspondences. Never trim suffixes globally.
    aliases = {"4290": "CID4290A", "4530": "CID4530N", "4404-1": "CID44041",
               "4497-1": "CID44971", "4499-1": "CID44991", "4517-1": "CID45171"}
    cases = cases.rename(columns={"Case ID": "case_id", "Subtype by IHC": "ihc_table1",
                                  "Treatment status": "treatment_status"})
    check_keys(cases.case_id, "supplementary case IDs")
    cases["sample_id"] = [aliases.get(x, "CID" + x) for x in cases.case_id]
    check_keys(cases.sample_id, "case-to-sample crosswalk")
    check(cases.treatment_status.isin(["Naïve", "Treated"]).all(), "Unknown treatment category")
    cases["neoadjuvant_documented"] = cases["Details of treatment"].str.strip().str.startswith("Neoadjuvant")
    types = types.rename(columns={"Tumour ID": "sample_id", "Clinical IHC": "ihc_table3"})
    check_keys(types.sample_id, "supplementary subtyping IDs")
    check(set(types.sample_id) <= set(cases.sample_id), "Orphan subtyping record")
    data = cases[["case_id", "sample_id", "ihc_table1", "treatment_status", "neoadjuvant_documented"]]
    return data.merge(types[["sample_id", "ihc_table3"]], on="sample_id", how="left", validate="1:1")


def sample_manifest(cells, bulk, raw):
    geo = geo_samples(raw)
    cases = clinical_samples(raw)
    check(set(cells.sample_id) == set(geo.sample_id) == set(cases.sample_id), "GEO and case IDs differ")
    check(set(bulk.columns) <= set(geo.sample_id), "Unpaired bulk column")
    manifest = geo.merge(cases, on="sample_id", validate="1:1")
    summaries = cells.assign(caf=cells.celltype_major.eq("CAFs")).groupby("sample_id").agg(
        n_cells=("cell_id", "size"), n_caf=("caf", "sum"), sc_subtype=("subtype", "first"),
        count_matches=("matches_nCount", "sum"), feature_matches=("matches_nFeature", "sum"))
    manifest = manifest.join(summaries, on="sample_id", validate="1:1")
    manifest["bulk_matched"] = manifest.sample_id.isin(bulk.columns)
    manifest["naive_paired"] = manifest.bulk_matched & manifest.treatment_status.eq("Naïve")
    manifest["bulk_column"] = manifest.sample_id.map({s: i for i, s in enumerate(bulk, 1)}).astype("Int64")
    manifest["spatial_id"] = manifest.sample_id.map({v: k for k, v in SHARED.items()})
    group = {"HER2+/ER+": "HER2+", "HER2+": "HER2+", "ER+": "ER+", "TNBC": "TNBC",
             "HER2_ER": "HER2+", "HER2": "HER2+", "ER": "ER+"}
    cols = ["ihc_table1", "ihc_table3", "geo_subtype", "sc_subtype"]
    check(all(set(manifest[k].dropna()) <= group.keys() for k in cols), "Unmapped subtype")
    manifest["subtype_conflict"] = manifest[cols].apply(lambda x: x.map(group)).nunique(axis=1).gt(1)
    return manifest


def join_positions(section_id, frame, positions):
    check_keys(frame.index, "filtered spot identifiers")
    check_keys(positions.index, "position identifiers")
    check(frame.patientid.eq(section_id).all(), "Unexpected Visium section ID")
    check(frame.subtype.nunique() == 1, "Multiple subtypes in one section")
    check(positions.in_tissue.isin([0, 1]).all() and (positions >= 0).all().all(),
          "Invalid Visium coordinates")
    for columns in [COORDS[2:4], COORDS[4:]]:
        check(not positions.duplicated(columns).any(), "Duplicate spatial coordinates")
    check(set(frame.index) <= set(positions.index), "Missing coordinates for filtered spots")
    joined = frame.join(positions, validate="1:1")
    # Ten deposited columns are outside the position file's tissue mask.
    # Keep their IDs and counts for audit only. They lack pathology labels.
    joined["pathology_missing"] = joined.Classification.isin(["NA", ""])
    joined["on_tissue_with_label"] = joined.in_tissue.eq(1) & ~joined.pathology_missing
    check((joined.in_tissue.eq(1) | joined.pathology_missing).all(),
          "Annotated spot outside tissue")
    joined.index.name = "spot_barcode"
    return joined.reset_index().rename(columns={"patientid": "section_id"})


def spatial(raw, samples):
    expected = set(SHARED) | ADDITIONAL
    check(set(SHARED.values()) <= set(samples.loc[samples.bulk_matched, "sample_id"]),
          "Missing expected matching sample")
    parts = {s: {} for s in expected}
    inputs = [("metadata.tar.gz", r"metadata/(\w+)_(metadata\.csv)"),
              ("spatial.tar.gz", r"spatial/(\w+)_spatial/(tissue_positions_list\.csv)"),
              ("filtered_count_matrices.tar.gz",
               r"filtered_count_matrices/(\w+)_filtered_count_matrix/(matrix\.mtx|features\.tsv|barcodes\.tsv)\.gz")]
    for archive, pattern in inputs:
        with tarfile.open(raw / archive, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                match = re.fullmatch(pattern, member.name)
                if not match and archive == "spatial.tar.gz" and member.name.endswith((".png", ".jpg", ".json")):
                    continue
                check(match is not None, f"Unexpected spatial member {member.name}")
                section, name = match.groups()
                check(section in parts and name not in parts[section], "Unexpected or repeated section member")
                stream = tar.extractfile(member)
                # The *.gz members are actually plain uncompressed text inside the tar.
                if name == "matrix.mtx":
                    value = counts(stream)
                elif name == "metadata.csv":
                    value = pd.read_csv(io.BytesIO(stream.read()), index_col=0, keep_default_na=False)
                elif name == "tissue_positions_list.csv":
                    value = pd.read_csv(io.BytesIO(stream.read()), header=None, names=COORDS,
                                        index_col=0, dtype={k: "int64" for k in COORDS[1:]})
                else:
                    value = read_ids(stream, name)
                parts[section][name] = value

    frames, features, manifest = [], [], []
    for section in sorted(parts):
        items = parts[section]
        matrix = items["matrix.mtx"]
        ids = items["features.tsv"]
        check(len(ids) == len(matrix[2]), f"Wrong spatial gene count in {section}")
        features.append(pd.DataFrame({"section_id": section, "symbol": ids,
                                      "matrix_row": np.arange(1, len(ids) + 1),
                                      "detected_spots": matrix[2]}))
        meta = match_columns(items["barcodes.tsv"], items["metadata.csv"], matrix)
        positions = items["tissue_positions_list.csv"]
        matched = join_positions(section, meta, positions)
        check(matched.matches_nCount.all() and matched.matches_nFeature.all(), "Spot totals do not match")
        shared_id = SHARED.get(section)
        if shared_id:
            clinical = samples.set_index("sample_id").loc[shared_id, "ihc_table1"]
            check(matched.subtype.eq({"ER+": "ER", "TNBC": "TNBC"}[clinical]).all(),
                  "Spatial and case subtypes disagree")
        manifest.append({"section_id": section, "overlap_sample_id": shared_id,
                         "link_type": ("additional" if not shared_id else
                                       "exact" if shared_id == section else "paper_alias"),
                         "spatial_subtype": matched.subtype.iloc[0],
                         "genes": len(ids), "all_positions": len(positions),
                         "in_tissue": int(positions.in_tissue.sum()),
                         "on_tissue_not_in_filtered_matrix": int(positions.in_tissue.sum() - matched.in_tissue.sum()),
                         "off_tissue_in_filtered_matrix": int(matched.in_tissue.eq(0).sum()),
                         "on_tissue_with_label": int(matched.on_tissue_with_label.sum()),
                         "filtered_spots": len(matched),
                         "missing_pathology": int(matched.pathology_missing.sum()),
                         "stroma_only": int(matched.Classification.eq("Stroma").sum()),
                         "invasive_including_mixed": int(matched.Classification.str.startswith("Invasive cancer").sum())})
        frames.append(matched)
    spots = pd.concat(frames, ignore_index=True)
    check(not spots.duplicated(["section_id", "spot_barcode"]).any(), "Duplicate section-spot pair")
    return spots, pd.concat(features, ignore_index=True), pd.DataFrame(manifest)


def export(frame, path):
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(path, sep="\t", index=False, compression=compression, lineterminator="\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bulk = read_bulk(RAW)
    print("Reading Wu single-cell matrix...", flush=True)
    cells, genes = read_sc(RAW)
    check(cells.matches_nCount.all() and cells.matches_nFeature.all(), "Cell totals do not match")
    samples = sample_manifest(cells, bulk, RAW)
    print("Reading Wu spatial matrices...", flush=True)
    spots, features, sections = spatial(RAW, samples)
    genes.insert(0, "matrix_row", np.arange(1, len(genes) + 1))
    genes["in_bulk"] = genes.symbol.isin(bulk.index)
    genes["n_sections"] = genes.symbol.map(features.groupby("symbol").size()).fillna(0).astype(int)
    genes["all_sections"] = genes.n_sections.eq(len(sections))
    paired = samples.loc[samples.bulk_matched]
    naive = samples.loc[samples.naive_paired]
    bulk_values = bulk.to_numpy()
    anchors = ["PI16", "COL11A1", "FAP", "LRRC15"]
    report = {
        "scope": "Source and identity audit only. Treatment is from Supplementary Table 1.",
        "single_cell": {
            "tumors": len(samples), "cells": len(cells), "genes": len(genes),
            "distinct_unprefixed_barcodes": int(cells.barcode.nunique()),
            "nonzero_coordinates": int(genes.sc_detected_cells.sum()),
            "author_cafs": int(samples.n_caf.sum()),
            "count_and_feature_matches": int((cells.matches_nCount & cells.matches_nFeature).sum()),
            "subtype_conflict": samples.loc[samples.subtype_conflict, "sample_id"].tolist(),
            "treated": samples.loc[samples.treatment_status.eq("Treated"), "sample_id"].tolist(),
            "neoadjuvant_documented": samples.loc[samples.neoadjuvant_documented, "sample_id"].tolist(),
        },
        "bulk": {
            "genes": len(bulk), "exact_matches": len(paired),
            "fractional_values": int(np.count_nonzero(bulk_values != np.floor(bulk_values))),
            "sc_without_bulk": samples.loc[~samples.bulk_matched, "sample_id"].tolist(),
            "treatment_naive_pairs": len(naive),
            "naive_caf_range": [int(naive.n_caf.min()), int(naive.n_caf.max())],
            "naive_caf_median": float(naive.n_caf.median()),
            "pairs_by_minimum_cafs": {
                key: {str(k): int((d.n_caf >= k).sum()) for k in [1, 10, 20, 30, 50, 100]}
                for key, d in [("all", paired), ("naive", naive)]
            },
        },
        "visium": {
            "sections": len(sections), "filtered_spots": len(spots),
            "nonzero_coordinates": int(features.detected_spots.sum()),
            "distinct_barcodes": int(spots.spot_barcode.nunique()),
            "on_tissue_missing_from_filtered": int(sections.on_tissue_not_in_filtered_matrix.sum()),
            "off_tissue_in_filtered": int(sections.off_tissue_in_filtered_matrix.sum()),
            "on_tissue_with_label": int(spots.on_tissue_with_label.sum()),
            "count_and_feature_matches": int((spots.matches_nCount & spots.matches_nFeature).sum()),
            "pathology_missing": int(spots.pathology_missing.sum()),
            "pathology_counts": spots.Classification.value_counts().sort_index().to_dict(),
            "exact_sample_ids": sorted(k for k, v in SHARED.items() if k == v),
            "paper_overlap_only": {k: v for k, v in SHARED.items() if k != v},
            "additional_sections": sorted(ADDITIONAL),
        },
        "gene_symbol_coverage": {
            "sc_and_bulk": int(genes.in_bulk.sum()),
            "sc_bulk_and_all_sections": int((genes.in_bulk & genes.all_sections).sum()),
            "anchors": {s: {"single_cell": s in set(genes.symbol), "bulk": s in bulk.index,
                            "n_sections": int(features.symbol.eq(s).sum())} for s in anchors},
        },
    }
    for name, frame in [("cells.tsv.gz", cells), ("samples.tsv", samples), ("genes.tsv", genes),
                        ("sections.tsv", sections), ("spots.tsv.gz", spots),
                        ("spatial_genes.tsv.gz", features),
                        ("bulk_genes.tsv.gz", pd.DataFrame({"matrix_row": np.arange(1, len(bulk)+1),
                                                           "symbol": bulk.index}))]:
        export(frame, OUT / name)
    output = ROOT / "reports/wu.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
