"""Screen the NCT02999477 paired-assay candidate without guessing patient links.

Read only metadata and assay structure. The authors' notebooks are parsed as JSON.
Their source code and outputs are never executed. No outcomes enter linkage.
"""
import json
import re
from html import unescape

import numpy as np
import openpyxl
import pandas as pd

from audit.atlas import require
from phase3.base import panels
from phase3b.paths import OUT, RAW
from phase3b.sources import write


NUCLEAR = RAW / "41467_2025_66659_MOESM3_ESM.xlsx"
BULK = RAW / "41467_2025_66667_MOESM5_ESM.xlsx"
WES = RAW / "41467_2025_66667_MOESM4_ESM.xlsx"
ARMS = RAW / "41467_2025_66667_MOESM8_ESM.xlsx"
BULK_NB = RAW / "2_Transcriptomic_landscape.ipynb"
GENOMIC_NB = RAW / "1_Genomic_landscape.ipynb"
RP = r"RP-2423_16466_([1-9][0-9]?)_([0-9]{6})"
ARM = {"Chemo->Combo": "A", "ICI->Combo": "B"}
BULK_ARM = {"Chemo->ICI": "A", "ICI->Chemo": "B"}


def unique(table, key):
    vals = table[key]
    require(vals.is_unique and vals.notna().all() and vals.ne("").all(), "Invalid " + key)


def sn_roster():
    meta = pd.read_excel(NUCLEAR, sheet_name="A_Metadata", keep_default_na=False)
    ct = pd.read_excel(NUCLEAR, sheet_name="E_Celltype", keep_default_na=False)
    for key in ["CCG_ID", "sample"]:
        unique(meta, key)
    require(len(meta) == 40 and meta.Patient.nunique() == 20, "Unexpected Fu roster")
    ccg = meta.CCG_ID.str.extract(r"^CCG1112d?_([0-9]{2})_(T[1-9])_[A-Z0-9_]+$")
    require(ccg.notna().all().all() and ("P" + ccg[0]).eq(meta.Patient).all()
            and (meta.Patient + "." + ccg[1]).eq(meta["sample"]).all(), "Invalid nuclear key")
    require(meta.Treatment_Arm.isin(ARM).all() and meta.BulkRNA_Profile.isin(["Y", "N"]).all()
            and meta.WES_Profile.isin(["Y", "N"]).all(), "Invalid metadata labels")
    unique(ct, "Sample")
    ct = ct.set_index("Sample")
    total = ct.loc["Total"]
    ct = ct.drop("Total")
    require(set(meta["sample"]) == set(ct.index) and (ct >= 0).all().all()
            and ct.sum().equals(total) and total.sum() == 249379, "Cell-count mismatch")
    meta["n_cells"] = meta["sample"].map(ct.sum(axis=1))
    meta["n_caf"] = meta["sample"].map(ct.CAF)
    meta["baseline"] = meta.Timepoint.eq("Baseline")
    meta["arm_code"] = meta.Treatment_Arm.map(ARM)
    meta["trial_number"] = meta.Patient.str[1:].astype(int)
    require(meta.baseline.sum() == 12 and meta.loc[meta.baseline, "Patient"].is_unique
            and meta.loc[meta.baseline, "BulkRNA_Profile"].eq("Y").all()
            and meta.BulkRNA_Profile.eq("Y").sum() == 31, "Changed timepoint or modality counts")
    return meta


def check_arms(meta):
    """Check agreement across releases. Arm cannot identify a patient."""
    for tab in ["SupplementaryTable3", "SupplementaryTable4"]:
        d = pd.read_excel(ARMS, sheet_name=tab, usecols=["casenum", "C_COHORT"])
        require(d.groupby("casenum").C_COHORT.nunique().eq(1).all(), "Contradictory clinical arm")
        codes = d.drop_duplicates().set_index("casenum").C_COHORT
        require(meta.trial_number.map(codes).eq(meta.arm_code).all(), "Case/arm contradiction")


def direct_links():
    """Direct patient/timepoint/sample triples displayed in the genomic notebook."""
    nb = json.loads(GENOMIC_NB.read_text(encoding="utf8"))
    plain = "".join(nb["cells"][4]["outputs"][0]["data"]["text/plain"])
    require(plain.splitlines()[0].split()[:2] == ["Patient", "Timepoint"], "Changed notebook keys")
    records = [row.split()[:3] for row in plain.splitlines()[1:] if row.startswith("RP-")]
    direct = pd.DataFrame(records, columns=["bulk_id", "Patient", "Timepoint"])
    unique(direct, "bulk_id")
    token = direct.bulk_id.str.extract("^" + RP + "$")[0]
    require(len(direct) == 5 and set(direct.Patient) == {"P17", "P22"}
            and ("P" + token.str.zfill(2)).eq(direct.Patient).all(), "Changed ID convention")
    return direct


def baseline_profiles():
    """Extract only RNA sample keys, subtype and arm in the authors' baseline output."""
    nb = json.loads(BULK_NB.read_text(encoding="utf8"))
    definition, shown = nb["cells"][15:17]
    require("rna.Timepoint=='Baseline'" in "".join(definition["source"])
            and "".join(shown["source"]).strip() == "dt_sub", "Unverified timepoint output")
    html = "".join(shown["outputs"][0]["data"]["text/html"])
    columns = re.findall("<th>(.*?)</th>", html.split("</thead>")[0])
    require(columns[0:2] == ["", "BluePrint"] and columns[3:5] == ["bulkRNA_PAM50", "Treatment_Arm"]
            and columns[6] == "SampleID", "Unexpected author table structure")
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", html, re.S):
        fields = re.findall("<t[dh]>(.*?)</t[dh]>", row)
        if fields and fields[0].startswith("RP-"):
            rows.append([unescape(fields[k]) for k in [0, 1, 3, 4]])
    df = pd.DataFrame(rows, columns=["candidate_bulk_id", "bulk_blueprint", "bulk_pam50", "bulk_arm"])
    unique(df, "candidate_bulk_id")
    require(len(df) == 14 and df.candidate_bulk_id.str.fullmatch(RP).all()
            and df.bulk_arm.isin(BULK_ARM).all(), "Unexpected baseline table")
    df["trial_number"] = df.candidate_bulk_id.str.extract(RP)[0].astype(int)
    unique(df, "trial_number")
    return df


def tpm_availability():
    """Stream the complete TPM axis. Never use row order to link samples."""
    book = openpyxl.load_workbook(BULK, read_only=True, data_only=True)
    try:
        rows = book["RNA-Seq_TPM"].iter_rows(values_only=True)
        first, *ids = next(rows)
        require(first == "Name" and len(ids) == len(set(ids)) == 87
                and all(re.fullmatch(RP, k) for k in ids), "Changed TPM columns")
        _, genes = panels()
        needed = set(genes)
        all_names, found = [], {}
        for row_number, (gene, *values) in enumerate(rows, start=2):
            all_names.append(gene)
            if gene in needed:
                require(gene not in found and np.isfinite(np.asarray(values, dtype=float)).all()
                        and np.min(values) >= 0, "Missing, duplicated or invalid TPM feature")
                found[gene] = row_number
    finally:
        book.close()
    require(len(all_names) == 57787, "Changed TPM gene denominator")
    qc = pd.read_excel(BULK, sheet_name="TableA RNA_QC_Metrics", usecols=["SampleID"])
    wes = pd.read_excel(WES, sheet_name="TableA WES_QC_Metrics", usecols=["SampleID"])
    unique(qc, "SampleID")
    unique(wes, "SampleID")
    extra = {"RP-2423_16466_25_093020"}
    require(len(qc) == 86 and len(wes) == 88
            and set(qc.SampleID) == set(ids) - extra
            and set(ids) - set(wes.SampleID) == extra
            and set(wes.SampleID) - set(ids) ==
            {"RP-2423_16466_28_100920", "RP-2423_16466_15_070819"},
            "Unexpected RNA quality-control or WES axis")
    shared = set(ids) & set(qc.SampleID) & set(wes.SampleID)
    details = dict(n_tpm_features=len(all_names), n_distinct_tpm_labels=len(set(all_names)),
                   n_tpm_profiles=len(ids), n_rna_qc=len(qc), n_wes=len(wes), n_shared=len(shared),
                   required_genes=len(needed), verified_tpm_rows=found,
                   missing_genes=sorted(needed - set(found)))
    return {sid: pos for pos, sid in enumerate(ids, 2) if sid in shared}, details


def link(meta, candidates, direct, columns, complete):
    """Preserve tantalizing numeric matches as diagnostics, separate from direct links."""
    require(candidates.candidate_bulk_id.isin(columns).all(), "Unresolved candidate RNA ID")
    candidates = candidates.assign(baseline=True)
    joined = meta.merge(candidates, how="left", on=["trial_number", "baseline"], validate="m:1")
    joined["explicitly_baseline"] = joined.candidate_bulk_id.notna()
    shown = joined.explicitly_baseline
    joined["candidate_tpm_column"] = joined.candidate_bulk_id.map(columns).astype("Int64")
    joined["candidate_arm_match"] = joined.bulk_arm.map(BULK_ARM).eq(joined.arm_code).where(shown)
    joined["candidate_pam50_match"] = joined.bulk_pam50.eq(joined.PAM50).where(shown)
    joined["candidate_blueprint_match"] = joined.bulk_blueprint.eq(joined.BluePrint).where(shown)
    # A published notebook explicitly labels baseline RP profiles, but its
    # patient-to-RP table covers other patients. Dates alone cannot resolve this.
    confirmed = direct[direct.Timepoint.eq("Baseline")][["Patient", "Timepoint", "bulk_id"]]
    joined = joined.merge(confirmed, on=["Patient", "Timepoint"], how="left", validate="m:1")
    joined["direct_link"] = joined.bulk_id.notna()
    joined["bulk_column"] = joined.bulk_id.map(columns).astype("Int64")
    joined["eligible"] = (joined.direct_link & joined.baseline & joined.BulkRNA_Profile.eq("Y")
                          & joined.bulk_column.notna() & joined.n_caf.gt(0) & complete)
    joined["link_evidence"] = np.select(
        [~joined.baseline, joined.direct_link, joined.explicitly_baseline],
        ["nonbaseline", "explicit_patient_and_timepoint", "numeric_candidate_only"],
        default="no_explicit_bulk_baseline")
    require(len(joined) == len(meta) and joined["sample"].is_unique
            and joined.loc[shown, "candidate_bulk_id"].is_unique, "Duplicate Fu join")
    return joined


def screen_fu():
    meta = sn_roster()
    check_arms(meta)
    direct = direct_links()
    candidates = baseline_profiles()
    columns, assay = tpm_availability()
    data = link(meta, candidates, direct, columns, not assay["missing_genes"])
    baseline = data[data.baseline]
    tentative = data[data.explicitly_baseline]
    summary = dict(study="NCT02999477", n_profiles=len(data), n_patients=data.Patient.nunique(),
                   n_cells=int(data.n_cells.sum()), n_caf=int(data.n_caf.sum()),
                   n_nuclear_with_bulk=int(data.BulkRNA_Profile.eq("Y").sum()),
                   n_baseline=len(baseline), min_baseline_caf=int(baseline.n_caf.min()),
                   max_baseline_caf=int(baseline.n_caf.max()),
                   n_baseline_rna_notebook=len(candidates), n_number_candidates=len(tentative),
                   n_candidate_arm_agreement=int(tentative.candidate_arm_match.sum()),
                   n_candidate_pam50_agreement=int(tentative.candidate_pam50_match.sum()),
                   n_candidate_blueprint_agreement=int(tentative.candidate_blueprint_match.sum()),
                   n_explicit_rp_patients=direct.Patient.nunique(), n_direct=int(data.direct_link.sum()),
                   n_eligible=int(data.eligible.sum()), assay=assay,
                   decision="Require a direct source record linking patient and baseline bulk profile.")
    OUT.mkdir(exist_ok=True, parents=True)
    data.to_csv(OUT / "fu_screen.tsv", index=False, sep="\t", lineterminator="\n")
    write(OUT / "fu.json", summary)
    return data


if __name__ == "__main__":
    screen_fu()
