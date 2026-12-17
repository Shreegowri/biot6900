"""Offline Pal and Wang source-barcode reconciliation after audit.atlas."""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/atlas"
ATLAS = ROOT / "data/derived/atlas"
OUT = ROOT / "data/derived/barcodes"
PREFIX = {"pal_2021": "pal", "wang_2024": "wang"}
KEY = ["batch", "donor_id"]
BARCODE = r"[ACGT]{16}-1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_lists(raw, links):
    """Require exactly one pinned source file for each selected accession."""
    paths = {}
    for file in sorted(raw.glob("*barcodes*.tsv.gz")):
        gsm = file.name.split("_", 1)[0]
        require(re.fullmatch(r"GSM[0-9]+", gsm) and gsm not in paths,
                f"Invalid or repeated barcode file prefix {gsm}")
        paths[gsm] = file
    require(set(paths) == set(links.gsm), "Source files differ from the listed GSMs")
    lists = {}
    for gsm, path in paths.items():
        with gzip.open(path, "rt", encoding="ascii") as f:
            lines = f.read().splitlines()
        require(lines and all(re.fullmatch(BARCODE, x) for x in lines),
                f"Invalid barcode in {gsm}")
        lists[gsm] = set(lines)
        require(len(lines) == len(lists[gsm]), f"Duplicate barcode in {gsm}")
    return lists


def reconcile(cells, links, lists):
    """Resolve each original atlas row only within its study and donor label."""
    require(cells.atlas_id.is_unique and cells.atlas_id.ne("").all(), "Nonunique atlas IDs")
    require(links.gsm.is_unique and set(links.gsm) == set(lists), "Invalid GSM crosswalk")
    require(set(cells.batch) <= PREFIX.keys(), "Unknown study")
    groups = cells.groupby(KEY, sort=True)
    by_donor = links.groupby(KEY, sort=True)
    require(set(groups.groups) == set(by_donor.groups), "Mismatch between donors and source links")
    results, summaries = [], []
    for (batch, donor), block in groups:
        require(block.patient_id.nunique() == 1 and block.patient_id.ne("").all(),
                "Each donor label must have exactly one patient key")
        group = block.copy()
        # Match the entire label. Never truncate a barcode or assign by a suffix.
        pattern = rf"^{PREFIX[batch]}__({BARCODE})(?:_[0-9]+)?$"
        codes = group.atlas_id.str.extract(pattern, expand=False)
        require(codes.notna().all(), f"Malformed atlas ID in {batch} {donor}")
        group["barcode"] = codes
        group["repeated_in_donor"] = codes.duplicated(keep=False)
        candidates = by_donor.get_group((batch, donor)).sort_values("gsm")
        # The barcode need only be unique within a single GSM. This local
        # index is discarded at each study-donor boundary.
        index = {}
        for gsm in candidates.gsm:
            for code in lists[gsm]:
                index.setdefault(code, []).append(gsm)
        options = [index.get(code, []) for code in codes]
        group["candidate_gsms"] = ["|".join(x) for x in options]
        group["n_candidates"] = [len(x) for x in options]
        group["status"] = "ambiguous"
        group.loc[group.n_candidates.eq(0), "status"] = "unmatched"
        unique = group.n_candidates.eq(1) & ~group.repeated_in_donor
        group.loc[unique, "status"] = "unique"
        group["gsm"] = group.candidate_gsms.where(unique, "")
        group["series"] = group.gsm.map(candidates.set_index("gsm").series).fillna("")
        require(group.series.ne("").equals(unique), "Missing GEO series for a resolved row")
        results.append(group)
        observed = set(codes)
        for entry in candidates.itertuples():
            compatible = codes.isin(lists[entry.gsm])
            assigned = group.gsm.eq(entry.gsm)
            summaries.append({
                "batch": batch, "donor_id": donor, "patient_id": group.patient_id.iloc[0],
                "series": entry.series, "gsm": entry.gsm, "title": entry.title,
                "source_barcodes": len(lists[entry.gsm]),
                "source_barcodes_absent_from_atlas_group": len(lists[entry.gsm] - observed),
                "unique_atlas_rows": int(assigned.sum()),
                "unique_caf_rows": int((assigned & group.is_caf).sum()),
                "ambiguous_candidate_rows": int((compatible & ~assigned).sum()),
            })
    result = pd.concat(results).loc[cells.index]
    require(result.atlas_id.equals(cells.atlas_id), "Atlas row order or count changed")
    require(not result[result.status.eq("unique")].duplicated(["gsm", "barcode"]).any(),
            "Multiple assignments to a single source barcode")
    return result, pd.DataFrame(summaries)


def summarize(block):
    ambiguous = block.status.eq("ambiguous")
    return {
        "atlas_rows": len(block),
        "donor_labels": len(block[KEY].drop_duplicates()),
        "patient_keys": int(block.patient_id.nunique()),
        "unique_rows": int(block.status.eq("unique").sum()),
        "ambiguous_rows": int(ambiguous.sum()),
        "unmatched_rows": int(block.status.eq("unmatched").sum()),
        "ambiguous_scoped_barcodes": len(block.loc[ambiguous, KEY + ["barcode"]].drop_duplicates()),
        "repeated_barcode_rows_within_donor": int(block.repeated_in_donor.sum()),
        "caf_rows": int(block.is_caf.sum()),
        "ambiguous_caf_rows": int((block.is_caf & ambiguous).sum()),
    }


def main():
    fields = ["atlas_id", "batch", "donor_id", "patient_id", "is_caf"]
    cells = pd.read_csv(ATLAS / "cells.tsv.gz", sep="\t", usecols=fields, dtype=str,
                        keep_default_na=False)
    links = pd.read_csv(ATLAS / "source_links.tsv", sep="\t", dtype=str, keep_default_na=False)
    cells = cells.loc[cells.batch.isin(PREFIX), fields].copy()
    links = links.loc[links.batch.isin(PREFIX)]
    require(cells.is_caf.isin(["True", "False"]).all(), "Unrecognized CAF flag")
    cells["is_caf"] = cells.is_caf.eq("True")
    linked, sources = reconcile(cells, links, source_lists(RAW, links))
    total = summarize(linked)
    require(total["unique_rows"] == int(sources.unique_atlas_rows.sum()), "Inconsistent totals")
    report = {
        "scope": "Atlas membership in published barcode lists within study and donor",
        "source_lists": len(sources),
        "total": total,
        "by_study": {k: summarize(g) for k, g in linked.groupby("batch")},
        "multiple_source_groups": [
            {"batch": batch, "donor_id": donor, **summarize(group),
             "sources": src[["series", "gsm", "source_barcodes", "unique_atlas_rows",
                             "ambiguous_candidate_rows"]].to_dict("records")}
            for (batch, donor), src in sources.groupby(KEY) if len(src) > 1
            for group in [linked.loc[linked.batch.eq(batch) & linked.donor_id.eq(donor)]]
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    linked.to_csv(OUT / "cells.tsv.gz", index=False, sep="\t", lineterminator="\n",
                  compression={"method": "gzip", "mtime": 0})
    sources.to_csv(OUT / "samples.tsv", index=False, sep="\t", lineterminator="\n")
    dst = ROOT / "reports/barcodes.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))
    require(total["unmatched_rows"] == 0, "Some atlas rows have no candidate source")


if __name__ == "__main__":
    main()
