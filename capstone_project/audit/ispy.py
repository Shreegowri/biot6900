"""Audit GEO GSE194040 and check clinical fields against the same trial's TCIA release.

Run from the capstone root after acquisition. The public, gene-level expression
matrix is read as published. No response associations or scores are calculated.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/ispy")
OUT = Path("data/derived/ispy")
MATRIX = "GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz"
CLINICAL = "ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx"
LEGACY = {"GPL20078": "GPL20078", "GPL30493": "GPL16233"}
TISSUE = "Breast cancer biopsy (pre-treatment)"
BINARY = ["hr", "her2", "mp", "pcr"]
# Exact released strings -> (trial arm, required HER2 if restricted by regimen).
# Different HER2-specific backbones are kept as separate source regimens.
REGIMENS = {
    "Paclitaxel": ("control", 0),
    "Paclitaxel + Trastuzumab": ("control", 1),
    "Paclitaxel + ABT 888 + Carboplatin": ("veliparib_carboplatin", 0),
    "Paclitaxel + AMG 386": ("trebananib", 0),
    "Paclitaxel + AMG-386": ("trebananib", 0),
    "Paclitaxel + AMG 386 + Trastuzumab": ("trebananib", 1),
    "Paclitaxel + MK-2206": ("MK-2206", 0),
    "Paclitaxel + MK-2206 + Trastuzumab": ("MK-2206", 1),
    "Paclitaxel + Neratinib": ("neratinib", None),
    "Paclitaxel + Ganetespib": ("ganetespib", 0),
    "Paclitaxel + Ganitumab": ("ganitumab", 0),
    "Paclitaxel + Pembrolizumab": ("pembrolizumab", 0),
    "Paclitaxel + Pertuzumab + Trastuzumab": ("pertuzumab_trastuzumab", 1),
    "T-DM1 + Pertuzumab": ("T-DM1_pertuzumab", 1),
}
MARKERS = ("PI16", "COL11A1", "LRRC15", "FAP", "COL1A1", "COL1A2",
           "COL3A1", "DCN", "PDGFRA", "ACTA2")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def annotate(frame: pd.DataFrame) -> pd.DataFrame:
    """Check patient identifiers and source-coded fields before any joins."""
    frame = frame.copy()
    require(frame.patient_id.str.fullmatch(r"[0-9]{6}", na=False).all(), "Invalid patient ID")
    for name in BINARY:
        require(frame[name].isin(["0", "1"]).all(), f"Invalid or missing {name}")
        frame[name] = frame[name].astype(int)
    require(frame.regimen.isin(REGIMENS).all(), "Unrecognized treatment regimen")
    for regimen, her2 in zip(frame.regimen, frame.her2, strict=True):
        expected = REGIMENS[regimen][1]
        require(expected is None or her2 == expected, "HER2 and regimen disagree")
    frame["arm"] = frame.regimen.map({k: v[0] for k, v in REGIMENS.items()})
    frame["subtype"] = "HR" + frame.hr.map({0: "-", 1: "+"}) + "/HER2" + frame.her2.map({0: "-", 1: "+"})
    return frame


def read_geo(path: Path, platform: str) -> pd.DataFrame:
    """Use the named characteristics in each column, never a positional patient key."""
    fields = {
        "!Sample_title": "title", "!Sample_geo_accession": "gsm",
        "!Sample_platform_id": "platform", "!Sample_supplementary_file": "raw_url",
        "!Sample_relation": "relation", "!Sample_source_name_ch1": "source_name",
        "!Sample_organism_ch1": "organism",
    }
    columns = {}
    series = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row:
                continue
            key, *values = row
            if key == "!series_matrix_table_begin":
                break
            if key == "!Series_geo_accession":
                series.extend(values)
            if key == "!Sample_characteristics_ch1":
                name = values[0].partition(": ")[0]
                prefix = name + ": "
                require(all(v.startswith(prefix) for v in values), f"Misaligned {name}")
                values = [v.removeprefix(prefix) for v in values]
                name = {"patient id": "patient_id", "arm": "regimen",
                        "adjustment method": "adjustment"}.get(name, name)
            elif key in fields:
                name = fields[key]
            else:
                continue
            require(name not in columns, f"Duplicate GEO field {name}")
            columns[name] = values
    require(series == ["GSE194040"], "Incorrect GEO accession")
    frame = annotate(pd.DataFrame(columns))
    require(frame.platform.eq(platform).all(), "Unexpected platform")
    require(frame.gsm.str.fullmatch(r"GSM[0-9]+").all(), "Invalid GEO sample ID")
    require(frame.organism.eq("Homo sapiens").all(), "Wrong organism")
    require((frame.source_name.eq(TISSUE) & frame.tissue.eq(TISSUE)).all(), "Wrong specimen timing")
    require(frame.adjustment.isin(["ComBat Adjust", "Linear Adjustment Factor"]).all(),
            "Unknown adjustment method")
    require(frame.relation.str.fullmatch(r"(?:Reanalysis of: GSM[0-9]+)?").all(),
            "Unexpected GEO reanalysis relation")
    frame["profile_id"] = frame.title.str.removeprefix("ISPY2_")
    for r in frame.itertuples():
        legacy = LEGACY[platform]
        require(r.title in {f"ISPY2_{r.patient_id}", f"ISPY2_{r.patient_id}-{legacy}"},
                f"Patient/title mismatch in {r.gsm}")
        require(r.raw_url.endswith(f"/{r.gsm}_{r.title}_{legacy}_SingleChannel_FullGenome+.txt.gz"),
                f"Raw assay pointer mismatch in {r.gsm}")
    return frame


def select_primary(profiles: pd.DataFrame) -> pd.DataFrame:
    """Resolve only the documented two-platform case. Leave both in the audit."""
    for key in ("gsm", "profile_id"):
        require(profiles[key].is_unique, f"Duplicate {key}")
    repeated = profiles.loc[profiles.patient_id.duplicated(keep=False)]
    require(set(repeated.patient_id) <= {"629606"}, "Unreviewed duplicate patient")
    if len(repeated):
        require(len(repeated) == 2 and set(repeated.profile_id) ==
                {"629606-GPL20078", "629606-GPL16233"} and set(repeated.platform) == set(LEGACY),
                "Unexpected repeated profiles")
        require(repeated[BINARY + ["regimen", "arm"]].nunique(dropna=False).eq(1).all(),
                "Discordant labels on repeated profiles")
    profiles = profiles.copy()
    profiles["primary"] = ~(profiles.patient_id.duplicated(keep=False) & profiles.platform.eq("GPL30493"))
    require(profiles.loc[profiles.primary, "patient_id"].is_unique, "Patient deduplication failed")
    return profiles


def clinical_check(patients: pd.DataFrame, clinical: pd.DataFrame):
    """Outer audit tracks both directions of non-overlap. Only GEO defines eligibility."""
    clinical = annotate(clinical.rename(columns={
        "Patient_ID": "patient_id", "HR": "hr", "HER2": "her2", "MP": "mp",
        "pCR": "pcr", "Arm": "regimen", "Age_at_Screening": "age",
        "Race": "race",
    }))
    keys = BINARY + ["regimen", "arm"]
    check = patients[["patient_id", *keys]].merge(
        clinical[["patient_id", *keys]], on="patient_id", how="outer",
        validate="one_to_one", indicator="source", suffixes=("_geo", "_tcia"),
    )
    check["source"] = check.source.cat.rename_categories(
        {"left_only": "geo_only", "right_only": "tcia_only"})
    both = check[check.source == "both"]
    for column in BINARY + ["arm"]:
        require(both[f"{column}_geo"].eq(both[f"{column}_tcia"]).all(),
                f"Conflicting {column} in TCIA and GEO")
    # Only this precisely identified formatting variant is allowed.
    normalized = both.regimen_geo.replace({"Paclitaxel + AMG-386": "Paclitaxel + AMG 386"})
    require(normalized.eq(both.regimen_tcia).all(), "Regimen disagreement between TCIA and GEO")
    demo = ["age", "race", "ethnicity", "menopausal_status"]
    extra = clinical[["patient_id", *demo]].copy()
    extra[demo] = extra[demo].replace({"": pd.NA, "NA": pd.NA, "NULL": pd.NA})
    extra["age"] = pd.to_numeric(extra.age, errors="raise").astype("Int64")
    result = patients.merge(extra, how="left", on="patient_id", validate="one_to_one",
                            indicator="demographic_source_match")
    result["demographic_source_match"] = result.demographic_source_match.eq("both")
    return result, check


def read_matrix(path: Path, profiles: pd.DataFrame):
    """Match the header explicitly and stream all assay rows with strict width checks."""
    symbols, rows = [], []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)  # no field for the symbol: one fewer header field than row values
        require(len(set(header)) == len(header), "Duplicate expression column label")
        require(set(header) == set(profiles.profile_id), "Expression and GEO profile IDs differ")
        ordered = profiles.set_index("profile_id").loc[header].reset_index()
        ordered["column"] = np.arange(1, len(header) + 1)  # 1-based among expression values
        for line, row in enumerate(reader, 2):
            require(len(row) == len(header) + 1, f"Wrong expression row width at line {line}")
            symbol, *cells = row
            require(bool(symbol) and symbol.strip() == symbol, f"Invalid feature at line {line}")
            n_missing = cells.count("NA")
            if n_missing:
                cells = ["nan" if v == "NA" else v for v in cells]
            values = np.asarray(cells, dtype=np.float64)
            require(np.isfinite(values).sum() + n_missing == len(header),
                    f"Unexpected non-finite expression at line {line}")
            rows.append(values)
            symbols.append(symbol)
    require(len(symbols) == len(set(symbols)) and len(symbols) > 0, "Duplicate or missing feature labels")
    matrix = np.stack(rows)
    del rows
    missing = np.isnan(matrix)
    ordered["n_missing_genes"] = missing.sum(axis=0)
    require(not missing.all(axis=0).any(), "Empty expression profile")
    digests = [hashlib.sha256(col.astype("<f8", copy=False).tobytes()).hexdigest() for col in matrix.T]
    require(len(set(digests)) == len(digests), "Identical expression profiles require review")
    ordered["float64_le_sha256"] = digests
    primary = ordered.primary.to_numpy()
    genes = pd.DataFrame({"row": np.arange(1, len(symbols) + 1), "symbol": symbols,
                          "n_missing_all": missing.sum(axis=1),
                          "n_missing_primary": missing[:, primary].sum(axis=1)})
    for platform in LEGACY:
        subset = primary & ordered.platform.eq(platform).to_numpy()
        genes[f"n_observed_{platform}"] = (~missing[:, subset]).sum(axis=1)
    return ordered, genes


def counts(frame: pd.DataFrame, keys: list[str]) -> list[dict]:
    result = frame.groupby(keys, dropna=False).pcr.agg(n="size", pcr="sum").reset_index()
    result["non_pcr"] = result.n - result.pcr
    return result.to_dict(orient="records")


def run(raw: Path = RAW, out: Path = OUT, report: Path = Path("reports/ispy.json")) -> dict:
    profiles = select_primary(pd.concat([
        read_geo(raw / f"GSE194040-{gpl}_series_matrix.txt.gz", gpl) for gpl in LEGACY
    ], ignore_index=True))
    profiles, genes = read_matrix(raw / MATRIX, profiles)
    clinical = pd.read_excel(raw / CLINICAL, sheet_name="ISPY2_n985_TCIA_clinical",
                             dtype=str, keep_default_na=False)
    patients, check = clinical_check(profiles[profiles.primary], clinical)
    require(len(genes) == 19134 and len(profiles) == 988 and len(patients) == 987,
            "Unexpected release dimensions, check source versions")
    require(patients.platform.value_counts().to_dict() == {"GPL20078": 654, "GPL30493": 333},
            "Unexpected primary platform mix")
    require(len(clinical) == 985 and int(patients.demographic_source_match.sum()) == 982,
            "Unexpected TCIA overlap")
    require(set(patients.regimen) == set(REGIMENS), "Unexpected treatment coverage")
    require(patients.pcr.sum() == 319, "Response counts differ from reviewed release")
    matched = check[check.source == "both"]
    marker_coverage = genes[genes.symbol.isin(MARKERS)]
    summary = {
        "accession": "GSE194040", "trial": "NCT01042379",
        "expression": "GEO pre-adjusted log2 Agilent gene-level matrix",
        "endpoint": "Trial-defined modified intention-to-treat pCR, 1 = yes, 0 = no",
        "profiles": len(profiles), "patients": len(patients), "features": len(genes),
        "pcr": int(patients.pcr.sum()), "non_pcr": int(patients.pcr.eq(0).sum()),
        "missing_clinical": patients[BINARY + ["regimen", "age", "race", "ethnicity",
                                               "menopausal_status"]].isna().sum().to_dict(),
        "reused_geo_assays": int(profiles.relation.ne("").sum()),
        "duplicate_profiles": profiles[profiles.patient_id.duplicated(keep=False)][
            ["patient_id", "profile_id", "gsm", "platform", "primary"]].to_dict("records"),
        "raw_regimens": patients.regimen.nunique(),
        "trial_arms": patients.arm.nunique(),
        "tcia": {
            "n": len(clinical), "matched": len(matched),
            "geo_only": check.loc[check.source == "geo_only", "patient_id"].tolist(),
            "tcia_only": check.loc[check.source == "tcia_only", "patient_id"].tolist(),
            "regimen_spelling_differences": int(matched.regimen_geo.ne(matched.regimen_tcia).sum()),
            "fields_agree_all_matched": BINARY + ["arm"],
        },
        "missing_measurements_all": int(genes.n_missing_all.sum()),
        "missing_measurements_primary": int(genes.n_missing_primary.sum()),
        "genes_with_missing_primary": int(genes.n_missing_primary.gt(0).sum()),
        "profiles_with_missing_primary": int(patients.n_missing_genes.gt(0).sum()),
        "fully_missing_genes_primary": int(genes.n_missing_primary.eq(len(patients)).sum()),
        "markers": marker_coverage.to_dict("records"),
        "absent_markers": sorted(set(MARKERS) - set(genes.symbol)),
        "subgroups": {"+".join(keys): counts(patients, keys) for keys in (
            ["arm"], ["subtype"], ["mp"], ["platform", "adjustment"], ["arm", "platform"])},
        "age_range": [int(patients.age.min()), int(patients.age.max())],
        "race_counts_as_recorded": patients.race.dropna().value_counts().to_dict(),
        "ethnicity_counts_as_recorded": patients.ethnicity.dropna().value_counts().to_dict(),
    }
    out.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    for name, frame in (("genes", genes), ("profiles", profiles), ("patients", patients),
                        ("source_crosswalk", check), ("regimens", pd.DataFrame(counts(patients, ["regimen", "arm"])))):
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False, lineterminator="\n")
    report.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    from audit.fetch import verify
    verify(["ispy"], online=False)
    result = run()
    print(f"I-SPY2: {result['profiles']} profiles, {result['patients']} patients, {result['pcr']} pCR")
