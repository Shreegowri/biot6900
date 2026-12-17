"""Feasibility screen for WUSTL HTAN breast samples. No expression pairing."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit.atlas import require
from audit.fetch import check
from phase3b.paths import RAW, OUT

BOOK = "43018_2024_773_MOESM2_ESM.xlsx"
PORTAL = "processed_syn_data.json.gz"
MANIFEST = "publications_manifest_all.json"
DOI = "https://doi.org/10.1038/s43018-024-00773-6"
FILE_IDS = "Publication-associated HTAN Parent Data File ID"
M_STAGE = "M categories for breast cancer"
ASSAYS = ("scRNA", "snRNA")
CAF_ROWS = {
    "scRNA": {"CAF", "cCAF", "mCAF", "vCAF"},
    "snRNA": {"cCAF", "mCAF", "vCAF", "dCAF"},
}
PRIOR = {"HT029B1": "previous breast cancer treatment", "HT128B1": "prior right breast"}


def verify_sources():
    lock = json.loads(Path("sources/phase3b.json").read_text(encoding="utf8"))
    for name in (BOOK, MANIFEST, PORTAL):
        ref = lock[name]
        require(ref["url"].startswith("https://"), "Invalid HTAN source")
        check(RAW / name, {"url": ref["url"]}, ref)


def file_rows(stream, chunk_size=1 << 20):
    """Stream the first JSON array from the pinned HTAN snapshot in bounded memory."""
    prefix = '{"files":['
    require(stream.read(len(prefix)) == prefix, "Unexpected HTAN portal schema")
    decoder = json.JSONDecoder()
    buf = ""
    pos = 0
    while True:
        if pos == len(buf):
            buf = stream.read(chunk_size)
            pos = 0
            require(bool(buf), "Truncated HTAN file list")
        if buf[pos] == "]":
            return
        if buf[pos] in ", \r\n\t":
            pos += 1
            continue
        require(buf[pos] == "{", "Invalid HTAN file entry")
        try:
            row, pos = decoder.raw_decode(buf, pos)
        except json.JSONDecodeError:
            more = stream.read(chunk_size)
            require(bool(more), "Incomplete HTAN file record")
            buf = buf[pos:] + more
            pos = 0
            continue
        yield row


def publication_components(publications, files):
    records = [r for r in publications if r.get("DOI") == DOI]
    require(len(records) == 1 and records[0]["HTAN Center ID"] == "HTA12",
            "Expected one WUSTL breast DOI")
    ids = records[0][FILE_IDS]
    require(isinstance(ids, list) and ids and len(ids) == len(set(ids))
            and all(k.startswith("HTA12_") for k in ids), "Invalid publication file keys")
    wanted, seen = set(ids), set()
    counts = Counter()
    for row in files:
        key = row.get("HTANDataFileID")
        if row.get("atlasid") != "HTA12" or key not in wanted:
            continue
        require(key not in seen, "Repeated HTAN publication file key")
        seen.add(key)
        counts[row["Component"]] += 1
    require(seen == wanted, "Unlinked HTAN publication file")
    return dict(sorted(counts.items()))


def assay_counts(table, assay, flagged):
    """The scRNA first-column header is blank in S1. Only that exception is allowed."""
    name = table.columns[0]
    if assay == "scRNA" and name == "Unnamed: 0":
        table = table.rename(columns={name: "Cell Type"})
    require(table.columns[0] == "Cell Type" and table.columns.is_unique, "Invalid cell type axis")
    require(table["Cell Type"].is_unique and not table["Cell Type"].eq("").any(),
            "Duplicate or empty HTAN cell type")
    types = table.set_index("Cell Type")
    require(set(types.columns) == set(flagged), f"{assay} flag and sample keys disagree")
    selected = {label for label in types.index if label.endswith("CAF")}
    require(selected == CAF_ROWS[assay], f"Check {assay} fibroblast annotations")
    counts = types.loc[sorted(selected)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    require(np.isfinite(counts).all() and (counts >= 0).all() and np.equal(counts, np.floor(counts)).all(),
            "Invalid HTAN fibroblast count")
    return pd.Series(counts.sum(axis=0).astype(np.int64), index=types.columns, dtype="Int64")


def annotate(cohort, cases, tables):
    d = cohort.copy()
    require(d.Sample_ID.is_unique and d.Sample_ID.ne("").all() and cases.is_unique
            and set(d.Case) == set(cases) and d.Case.ne("").all(),
            "Specimen and case axes do not reconcile")
    require(d.groupby("Case")[["Treatment", "Treatment_notes", M_STAGE]].nunique(dropna=False)
            .le(1).all().all(), "Conflicting treatment or M categories within case")
    for flag in ["Bulk_RNA", *ASSAYS]:
        require(pd.api.types.is_bool_dtype(d[flag]) and not d[flag].isna().any(),
                f"Expected explicit boolean {flag}")
    for assay in ASSAYS:
        counts = assay_counts(tables[assay], assay, d.loc[d[assay], "Sample_ID"])
        d[assay + "_caf"] = d.Sample_ID.map(counts).astype("Int64")
        require(d[assay + "_caf"].notna().equals(d[assay]), "Missing assay treated as zero")
    d["same_sample"] = d.Bulk_RNA & (d.scRNA | d.snRNA)
    d["treatment_none"] = d.Treatment.str.strip().str.lower().eq("none")
    notes = d.Treatment_notes.str.strip().str.lower()
    review = d.treatment_none & ~notes.isin(["na", ""])
    for case, text in zip(d.Case[review], notes[review]):
        require(case in PRIOR and PRIOR[case] in text, "Review newly identified treatment note")
    d["prior_breast_treatment"] = d.Case.isin(PRIOR)
    require(review.equals(d.prior_breast_treatment), "Review disagreement in prior breast treatment")
    # M category is a case attribute. M1 and N1 sample suffixes are separate checks.
    d["m1_category"] = d[M_STAGE].str.contains(r"M1", case=False)
    d["m1_sample"] = d.Sample_ID.str.contains(r"_M1(?:$|[A-Z])")
    d["non_primary_suffix"] = d.Sample_ID.str.contains(r"_(?:M|N)\d")
    d["screen_eligible"] = (d.same_sample & d.treatment_none & ~d.prior_breast_treatment
                            & ~d.m1_category & ~d.non_primary_suffix)
    return d.drop(columns=["Treatment_notes"])


def size(frame):
    return {"samples": len(frame), "cases": int(frame.Case.nunique())}


def support(frame, minimum):
    """Test each assay separately in each specimen before taking unions by case."""
    sc = frame.scRNA_caf.ge(minimum).fillna(False)
    sn = frame.snRNA_caf.ge(minimum).fillna(False)
    return {"scRNA": size(frame[sc]), "snRNA": size(frame[sn]),
            "either": size(frame[sc | sn]), "both_same_sample": size(frame[sc & sn]),
            "both_assays_unique_cases": len(set(frame.loc[sc, "Case"]) & set(frame.loc[sn, "Case"]))}


def summarize(frame):
    pairs = frame[frame.same_sample]
    none = pairs[pairs.treatment_none]
    eligible = frame[frame.screen_eligible]
    return dict(source_doi=DOI, cohort=size(frame), any_cell_or_nucleus=size(frame[frame.scRNA | frame.snRNA]),
                scRNA=size(frame[frame.scRNA]), snRNA=size(frame[frame.snRNA]),
                assay_entries=int(frame.scRNA.sum() + frame.snRNA.sum()),
                bulk_flag=size(frame[frame.Bulk_RNA]), either_plus_bulk=size(pairs),
                treatment_none_plus_bulk=size(none), prior_breast_treatment=size(none[none.prior_breast_treatment]),
                m1_category=size(frame[frame.m1_category]), m1_sample=size(frame[frame.m1_sample]),
                m1_sample_plus_bulk=size(pairs[pairs.m1_sample]), eligible=size(eligible),
                eligible_m_categories=eligible[M_STAGE].value_counts().to_dict(),
                caf_totals={assay: int(frame[assay + "_caf"].sum()) for assay in ASSAYS},
                caf_support={label: {str(k): support(data, k) for k in (0, 1, 20, 50)}
                             for label, data in (("same_sample", pairs), ("screen_eligible", eligible))})


def screen_htan():
    """Verify metadata and save a private specimen ledger plus aggregate-only evidence."""
    verify_sources()
    with pd.ExcelFile(RAW / BOOK) as book:
        fields = ["Sample_ID", "Case", "Bulk_RNA", *ASSAYS, "Treatment", "Treatment_notes", M_STAGE]
        cohort = book.parse("S1 Cohort_information", header=1, keep_default_na=False, usecols=fields)
        cases = book.parse("S1 Cases", keep_default_na=False).iloc[:, 0]
        tables = {k: book.parse("S1 HTAN_BRCA_" + k, header=1, keep_default_na=False) for k in ASSAYS}
    frame = annotate(cohort, cases, tables)
    summary = summarize(frame)
    for key, expected in {"cohort": (70, 39), "any_cell_or_nucleus": (57, 37),
                          "scRNA": (31, 14), "snRNA": (30, 27),
                          "either_plus_bulk": (43, 31), "treatment_none_plus_bulk": (35, 25),
                          "eligible": (32, 23), "m1_sample_plus_bulk": (0, 0)}.items():
        require(summary[key] == dict(samples=expected[0], cases=expected[1]), f"Recheck HTAN {key}")
    publications = json.loads((RAW / MANIFEST).read_text(encoding="utf8"))
    with gzip.open(RAW / PORTAL, "rt", encoding="utf8") as f:
        types = publication_components(publications, file_rows(f))
    bulk = {k: n for k, n in types.items() if k.startswith("BulkRNA")}
    require(sum(types.values()) == 1052 and bulk == {"BulkRNA-seqLevel1": 106},
            "Changed HTAN publication inventory. Review before any pairing.")
    summary.update(publication_files=sum(types.values()), component_counts=types,
                   processed_bulk_files=0, expression_pairing_authorized=False,
                   scope="Publication-linked HTA12 inventory only. Metadata flags do not establish accessible pairs.")
    OUT.mkdir(exist_ok=True, parents=True)
    frame.to_csv(OUT / "htan_screen.tsv", sep="\t", index=False, lineterminator="\n")
    (OUT / "htan.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                   encoding="utf8")
    return frame


if __name__ == "__main__":
    screen_htan()
