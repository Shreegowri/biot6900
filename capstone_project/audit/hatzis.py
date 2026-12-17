"""Audit Hatzis arrays offline. Children supply checks, never extra cases."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/hatzis"
OUTPUT = ROOT / "data/derived/hatzis"
REPORT = ROOT / "reports/hatzis.json"
PARENT, DISCOVERY, VALIDATION = "GSE25066", "GSE25055", "GSE25065"
RESPONSE = "pathologic_response_pcr_rd"
PROBES = 22_283


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_samples(lines, accession):
    """A single GEO characteristics row can contain two different field names."""
    fields, characteristics, series_gsms, relations = {}, [], [], []
    series_id = None
    for line in lines:
        if not line:
            continue
        key, *values = line
        if key == "!series_matrix_table_begin":
            break
        if key == "!Series_geo_accession":
            series_id = values[0]
        elif key == "!Series_sample_id":
            series_gsms.extend(values[0].split())
        elif key == "!Series_relation":
            relations.extend(values)
        elif key == "!Sample_characteristics_ch1":
            characteristics.append(values)
        elif key.startswith("!Sample_"):
            field = key.removeprefix("!Sample_")
            require(field not in fields, f"Duplicate sample field {field}")
            fields[field] = values
    else:
        raise ValueError("Missing series table")
    require(accession == series_id, f"Expected {accession}, found {series_id}")
    expected = ({f"SuperSeries of: {DISCOVERY}", f"SuperSeries of: {VALIDATION}"}
                if accession == PARENT else {f"SubSeries of: {PARENT}"})
    require(expected.issubset(relations), f"Invalid SuperSeries linkage in {accession}")
    gsms = fields.pop("geo_accession")
    require(len(gsms) == len(set(gsms)) > 0, "Repeated or empty GSM list")
    require(all(re.fullmatch(r"GSM[0-9]+", s) for s in gsms), "Malformed GSM")
    require(Counter(series_gsms) == Counter(gsms), "Series and sample accessions differ")
    require(all(len(v) == len(gsms) for v in fields.values()), "Sample metadata width mismatch")
    records = [dict() for _ in gsms]
    for values in characteristics:
        require(len(values) == len(gsms), "Characteristic width mismatch")
        for gsm, record, token in zip(gsms, records, values, strict=True):
            if token == "":
                continue
            field, sep, value = token.partition(": ")
            require(sep and field and value, f"Malformed characteristic in {gsm}")
            require(field not in record and field not in fields, f"Duplicate {field} in {gsm}")
            record[field] = value
    index = pd.Index(gsms, name="geo_accession")
    samples = pd.DataFrame(fields, index=index).join(pd.DataFrame(records, index=index).fillna(""))
    require(samples.platform_id.eq("GPL96").all(), "Unexpected expression platform")
    require(samples.taxid_ch1.eq("9606").all(), "Unexpected species")
    require(samples.data_processing.str.contains("MAS 5.0", regex=False).all(), "Unknown processing")
    return samples


def read_series(path: Path, accession: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return source annotations indexed by GSM and unmodified log2 probes by GSM."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        samples = parse_samples(reader, accession)
        key, *gsms = next(reader)
        require(key == "ID_REF" and gsms == samples.index.tolist(),
                "Expression header must match the ordered GSM metadata exactly")
        require(samples.data_row_count.eq(str(PROBES)).all(), "Unexpected GPL96 feature count")
        values = np.empty((PROBES, len(gsms)), dtype=np.float64)
        probes = []
        for row in reader:
            if row == ["!series_matrix_table_end"]:
                break
            i = len(probes)
            require(i < PROBES and len(row) == len(gsms) + 1 and row[0], f"Bad matrix row {i}")
            probes.append(row[0])
            values[i] = row[1:]
        else:
            raise ValueError("Truncated expression table")
        require(not any(reader), "Unexpected content after expression table")
    require(len(probes) == len(set(probes)) == PROBES, "Incomplete or duplicate probe sets")
    require(np.isfinite(values).all(), "Missing or non-finite microarray value")
    return samples, pd.DataFrame(values, index=pd.Index(probes, name="probe_id"), columns=gsms)


def verify_child(parent, child, seen):
    """Compare all metadata and all measurements by identifiers, even if reordered."""
    meta, matrix = parent
    submeta, submatrix = child
    ids = submeta.index
    require(ids.is_unique and not set(ids).intersection(seen), "SubSeries GSM overlap")
    require(ids.isin(meta.index).all(), "SubSeries has foreign samples")
    require(set(submeta.columns).issubset(meta.columns), "Unexpected child annotation")
    require(meta.loc[ids].equals(submeta.reindex(columns=meta.columns, fill_value="")),
            "Sample annotations disagree between series")
    require(submatrix.index.is_unique and set(matrix.index) == set(submatrix.index),
            "Different probe universe")
    require(matrix.columns.equals(meta.index) and submatrix.columns.equals(ids),
            "Expression and sample GSMs misaligned")
    require(matrix.loc[submatrix.index, ids].equals(submatrix), "Discrepant expression values")


def probe_mapping(anno):
    """Retain raw GPL96 tokens and classify controls and ambiguous probes explicitly."""
    tab = anno[["ID", "Gene symbol", "Gene ID", "Platform_SPOTID"]].copy()
    tab.columns = ["probe_id", "source_symbol", "source_entrez", "control_flag"]
    require(tab.probe_id.is_unique and tab.probe_id.ne("").all(), "Invalid probe ID")
    control = tab.control_flag.eq("--Control")
    require(control.equals(tab.probe_id.str.startswith("AFFX-")), "Control annotations disagree")
    symbol, entrez = tab.source_symbol, tab.source_entrez
    multi = symbol.str.contains("///", regex=False) | entrez.str.contains("///", regex=False)
    missing = symbol.eq("") | entrez.eq("")
    valid = symbol.str.fullmatch(r"[A-Za-z0-9._/-]+") & entrez.str.fullmatch(r"[1-9]\d*")
    tab["status"] = np.select(
        [control, missing, multi, ~valid], ["control", "unmapped", "multiple_genes", "malformed"],
        default="direct",
    )
    tab["x_probe"] = tab.probe_id.str.endswith("_x_at")
    genes = tab.loc[tab.status.eq("direct"), ["probe_id", "source_symbol", "source_entrez", "x_probe"]]
    genes = genes.rename(columns={"source_symbol": "symbol", "source_entrez": "entrez_id"})
    pairs = genes[["symbol", "entrez_id"]].drop_duplicates()
    require(pairs.symbol.is_unique and pairs.entrez_id.is_unique, "Conflicting source gene identity")
    genes["probe_sets_per_gene"] = genes.groupby("entrez_id").probe_id.transform("size")
    return tab, genes


def read_annotation(path, probes):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        metadata = []
        for line in handle:
            if line.strip() == "!platform_table_begin":
                break
            metadata.append(line.rstrip())
        require("!Annotation_platform = GPL96" in metadata and
                "!Annotation_platform_organism = Homo sapiens" in metadata,
                "Expected human GPL96 annotation")
        date = next(line.split(" = ")[1] for line in metadata if line.startswith("!Annotation_date"))
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        use = ["ID", "Gene symbol", "Gene ID", "Platform_SPOTID"]
        positions = [header.index(field) for field in use]
        records = []
        for row in reader:
            if row == ["!platform_table_end"]:
                break
            require(len(row) == len(header), "Malformed GPL annotation")
            records.append([row[i] for i in positions])
        else:
            raise ValueError("Truncated GPL annotation")
    tab, genes = probe_mapping(pd.DataFrame(records, columns=use))
    require(set(probes) == set(tab.probe_id), "Probe coverage mismatch between series and annotation")
    return tab, genes, date


def clinical_flags(frame):
    """Derive outcome and receptor eligibility from observed fields only."""
    for key in ["er_status_ihc", "pr_status_ihc", "her2_status"]:
        require(frame[key].isin(["N", "P", "I", "NA"]).all(), f"Unknown {key}")
    require(frame[RESPONSE].isin(["pCR", "RD", "NA"]).all(), "Unexpected pCR/RD label")
    er, pr = frame.er_status_ihc, frame.pr_status_ihc
    frame = frame.copy()
    frame["hr"] = np.select(
        [er.eq("P") | pr.eq("P"), er.eq("N") & pr.eq("N")], ["P", "N"], default="unknown"
    )
    frame["pcr"] = frame[RESPONSE].map({"pCR": 1, "RD": 0}).astype("Int64")
    frame["clinical_filter"] = np.select(
        [frame.pcr.isna(), frame.her2_status.ne("N"), frame.hr.eq("unknown")],
        ["missing_response", "HER2_not_confirmed_negative", "unresolved_HR"], default="eligible"
    )
    eligible = frame.clinical_filter.eq("eligible")
    frame["preop_replication"] = eligible & frame.subseries.eq(DISCOVERY)
    frame["mixed_timing_sensitivity"] = eligible & frame.subseries.eq(VALIDATION)
    return frame


def patient_table(meta, memberships):
    """Source/sample is a study-local participant proxy. GSM identifies the assay."""
    require(meta.index.is_unique and set(meta.index) == set(memberships), "GSM union mismatch")
    require(meta["sample id"].eq(meta.title).all(), "Sample ID and title disagree")
    require(meta["sample id"].is_unique and meta["sample id"].ne("").all(), "Repeated sample ID")
    name = "breast cancer, sample " + meta.source + "-" + meta["sample id"]
    require(meta.source_name_ch1.eq(name).all(), "Sample ID and source name disagree")
    cel_names = meta.supplementary_file.str.rsplit("/", n=1).str[-1]
    originals = []
    for gsm, cel in cel_names.items():
        require(cel.startswith(gsm + "_") and cel.endswith(".CEL.gz"), "CEL link mismatch")
        originals.append(cel.removeprefix(gsm + "_"))
    require(len(set(originals)) == len(meta), "Duplicate original CEL name")
    columns = ["source", "sample id", "age_years", "er_status_ihc", "pr_status_ihc",
               "her2_status", "clinical_t_stage", "clinical_nodal_status", "clinical_ajcc_stage",
               "grade", "type_taxane", RESPONSE]
    frame = meta[columns].copy().rename(columns={"sample id": "sample_id"})
    frame.insert(0, "patient_id", frame.source + ":" + frame.sample_id)
    require(frame.patient_id.is_unique, "Repeated source/sample participant proxy")
    frame.insert(1, "subseries", frame.index.map(memberships))
    frame["original_cel"] = originals
    # Only groups with an unambiguous method in Hatzis et al. Methods / Tables 1–2.
    discovery = frame.subseries.eq(DISCOVERY)
    frame["sampling_by_study_group"] = np.select(
        [discovery & frame.source.eq("ISPY"), discovery & frame.source.eq("MDACC"),
         ~discovery & frame.source.eq("USO")], ["core", "FNA", "FNA"], default="unresolved"
    )
    frame["treatment_timing_by_study_group"] = np.where(
        discovery, "all_neoadjuvant", "mixed_unresolved"
    )
    require(frame.loc[discovery, "type_taxane"].eq("").all(), "Unexpected discovery taxane")
    require(frame.loc[~discovery, "type_taxane"].isin(["Taxol", "Taxotere"]).all(),
            "Unexpected validation taxane")
    return clinical_flags(frame).reset_index()


def counts(series):
    return {k: int(v) for k, v in series.value_counts().sort_index().items()}


def clinical_summary(frame):
    def total(eligible):
        return {"patients": int(eligible.sum()), "events": int(frame.loc[eligible, "pcr"].sum())}

    return {
        "profiles": len(frame),
        "age_missing": int(pd.to_numeric(frame.age_years, errors="coerce").isna().sum()),
        "source": counts(frame.source),
        "sampling_by_study_group": counts(frame.sampling_by_study_group),
        "timing_by_study_group": counts(frame.treatment_timing_by_study_group),
        "taxane": counts(frame.type_taxane.replace("", "not_provided")),
        "response": counts(frame[RESPONSE]),
        "observed_outcome": total(frame.pcr.notna()),
        "er_ihc": counts(frame.er_status_ihc),
        "pr_ihc": counts(frame.pr_status_ihc),
        "her2": counts(frame.her2_status),
        "hr": counts(frame.hr),
        "sequential_filter": counts(frame.clinical_filter),
        "eligible_before_timing_filter": total(frame.clinical_filter.eq("eligible")),
        "preop_replication": total(frame.preop_replication),
        "mixed_timing_sensitivity": total(frame.mixed_timing_sensitivity),
    }


def main():
    def read(accession):
        return read_series(RAW / f"{accession}_series_matrix.txt.gz", accession)

    meta, matrix = read(PARENT)
    memberships = {}
    for series, expected in [(DISCOVERY, 310), (VALIDATION, 198)]:
        child = read(series)
        require(len(child[0]) == expected, f"Unexpected {series} size")
        verify_child((meta, matrix), child, memberships)
        memberships.update(dict.fromkeys(child[0].index, series))
        del child
    patients = patient_table(meta, memberships)
    probes, genes, annotation_date = read_annotation(RAW / "GPL96.annot.gz", matrix.index)

    values = matrix.to_numpy()
    # Hash equal numerical profiles by their full little-endian bytes. Different
    # GSMs could otherwise mask repeated columns transcribed under new IDs.
    profiles = [hashlib.sha256(v.astype("<f8").tobytes()).digest() for v in values.T]
    require(len(set(profiles)) == len(profiles), "Repeated microarray expression profile")
    require((np.ptp(values, axis=0) > 0).all(), "Constant sample profile")
    report = {
        "series": PARENT,
        "identity": {
            "patient_id_basis": "GEO source and sample ID, proxy under one array per participant",
            "unique_gsm": len(memberships),
            "distinct_sample_ids": patients.sample_id.nunique(),
            "distinct_original_cel_names": patients.original_cel.nunique(),
            "child_gsm_overlap": 0,
            "parent_equals_disjoint_union": True,
            "all_sample_metadata_agree": True,
            "expression_values_verified_against_children": int(values.size),
        },
        "matrix": {
            "platform": "GPL96",
            "units": "MAS5 log2 intensities scaled to a 1322-gene breast cancer reference",
            "probe_sets": values.shape[0],
            "samples": values.shape[1],
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "zero_values": int((values == 0).sum()),
            "nonfinite_values": 0,
            "duplicate_profile_columns": 0,
            "constant_probe_sets": int((np.ptp(values, axis=1) == 0).sum()),
            "duplicate_probe_value_rows": int(matrix.duplicated().sum()),
        },
        "annotation": {
            "source_date": annotation_date,
            "probe_status": counts(probes.status),
            "direct_symbols": genes.symbol.nunique(),
            "direct_gene_ids": genes.entrez_id.nunique(),
            "multi_probe_genes": int((genes.entrez_id.value_counts() > 1).sum()),
            "direct_x_probes": int(genes.x_probe.sum()),
            "direct_probe_counts_by_raw_symbol": {
                g: int(genes.symbol.eq(g).sum()) for g in ["FAP", "LRRC15", "PI16", "COL11A1"]
            },
        },
        "clinical": {PARENT: clinical_summary(patients), **{
            key: clinical_summary(group) for key, group in patients.groupby("subseries")
        }},
        "limitations": [
            "Patient identity beyond study-local sample labels cannot be proven.",
            "GSE25065 includes partial and postoperative regimens without per-row timing.",
            "Source ISPY is the earlier I-SPY study. These IDs are unrelated to I-SPY2 RIDs.",
            "No I-SPY2 arm or MammaPrint equivalents are supplied.",
            "Sampling is attributed only for study groups with one documented method.",
            "GEO pCR/RD is not the combined pCR or RCB-I endpoint.",
            "Current gene identities require separate reference reconciliation.",
        ],
    }
    expected_sources = {DISCOVERY: {"MDACC": 227, "ISPY": 83},
                        VALIDATION: {"MDACC": 86, "LBJ/IN/GEI": 58, "USO": 54}}
    for series, expected in expected_sources.items():
        require(report["clinical"][series]["source"] == expected, "Source counts differ from Table 1")
    require(report["clinical"][PARENT]["observed_outcome"] == {"patients": 488, "events": 99},
            "pCR denominator differs from the published GEO reanalysis")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    for name, frame in [("patients", patients), ("probes", probes), ("genes", genes)]:
        frame.to_csv(OUTPUT / f"{name}.tsv", sep="\t", index=False, lineterminator="\n")
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"{PARENT}: {len(patients)} profiles, {patients.pcr.count()} labeled, "
          f"{patients.preop_replication.sum()} preoperative replication candidates")


if __name__ == "__main__":
    main()
