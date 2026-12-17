"""Check independent biological units, reserved data and the Phase 2 release inventory."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from audit.atlas import require
from audit.snapshot import fingerprint

REFERENCE = Path("evidence/phase2")
ROOT = Path("work/phase2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory(root=ROOT):
    files = sorted(p for p in root.rglob("*") if p.is_file() and
                   p.name.endswith((".tsv",".tsv.gz",".json")))
    return {p.relative_to(root).as_posix():fingerprint(p) for p in files}


def summarize(root=ROOT):
    p = root/"primary"
    qc = pd.read_csv(root/"qc_by_patient.tsv",sep="\t")
    qc = qc.loc[qc.batch.ne("wang_2024")].copy()
    require(qc.patient_id.is_unique and qc.batch.nunique()==5, "Primary patient or source count")
    cells = pd.read_csv(p/"nmf_cells.tsv.gz",sep="\t",index_col="atlas_id")
    patients = pd.read_csv(p/"nmf_patients.tsv",sep="\t").set_index("patient_id")
    trajectory = pd.read_csv(p/"trajectory_cells.tsv",sep="\t",index_col="atlas_id")
    require(cells.index.is_unique and trajectory.index.is_unique and patients.index.is_unique,
            "Duplicate cell or patient key")
    require(cells.loc[trajectory.index,"patient_id"].equals(trajectory.patient_id)
            and cells.loc[trajectory.index,"raw_row"].equals(trajectory.raw_row), "Graph key mismatch")
    per_person = cells.groupby("patient_id").size()
    expected = qc.set_index("patient_id").selected_caf.sort_index()
    require(per_person.equals(expected[expected.gt(0)]) and per_person.equals(patients.n_cells.sort_index()),
            "Primary QC, NMF and patient rows differ")
    require(patients.eligible_for_fit.eq(patients.n_cells.ge(20)).all()
            and patients.sampled_primary.le(48).all() and trajectory.groupby("patient_id").size().max()<=120,
            "Sampling limits violated")
    require(cells.batch.isin(qc.batch.unique()).all(), "Unexpected source after QC")
    n = read_json(p/"nmf.json")
    t = read_json(p/"trajectory.json")
    b = read_json(p/"bridge.json")
    initial = read_json(root/"nmf.json")
    weights = pd.read_csv(p/"nmf_weights.tsv",sep="\t").set_index("symbol").weight
    first = pd.read_csv(root/"nmf_weights.tsv",sep="\t").set_index("symbol").weight
    require(weights.index.is_unique and np.isclose(weights.sum(),1)
            and not set(weights.index)&{"FAP","LRRC15"},"Invalid panel")
    require(b["cells_reconciled"]==len(cells) and t["primary"]["sampled"]==len(trajectory)
            and n["primary"]["train_patients"]==int(patients.eligible_for_fit.sum()),
            "Cross-module denominators drifted")
    stability = pd.read_csv(p/"trajectory_stability.tsv",sep="\t").set_index("comparison")
    pal = read_json(root/"pal.json")
    wang = read_json(root/"wang.json")
    require(len(wang["samples_with_top_gene_mismatch"])==11 and wang["selected_caf"]==58,
            "Review Wang exclusions")
    return {
        "discovery":{"patients":len(qc),"studies":qc.batch.nunique(),
            **{k:int(qc[k].sum()) for k in ["cells","qc_pass","is_caf","selected_caf","supported_caf",
                                             "extra_myofibroblast"]},
            "patients_by_minimum_cafs": {str(k):int((qc.selected_caf>=k).sum()) for k in [1,20,50,100]}},
        "source_checks":{"pal":pal,"wang":wang},
        "nmf":{"primary":n["primary"],"eligible_cells":n["eligible_cells"],
               "groups":n["groups"],"passes":n["promote"],"study_omitted_rho":n["study_out_spearman_eligible"],
               "fixed_marker_rho":n["marker_spearman_eligible"],
               "sensitivity":[{k:s[k] for k in ("kind","train_patients","shared","cosine","passed")}
                              for s in n["sensitivity"]]},
        "trajectory":{"passes":t["passes_minimum_checks"],"checks":t["checks"],
            **{k:t["primary"][k] for k in ["sampled","connected","eligible","positive","delta_balance",
                  "same_study","expected_same_study","same_patient","expected_same_patient"]},
            "alternate_root_rho":float(stability.loc["alternate","median_rho"]),
            "reversed_root_rho":float(stability.loc["reverse","median_rho"]),
            "omit_pal_median_balance_change":float(stability.loc["omit_pal_2021","delta_balance"])},
        "assay_and_specificity":b,
        "prior_to_quarantine":{"nmf_passes":initial["promote"],"nmf_shared_panel_genes":len(
             weights.index.intersection(first.index)), "trajectory_passes":read_json(root/"trajectory.json")[
                 "passes_minimum_checks"]},
    }


def check():
    # Prevent a future assay refresh from silently using unreliable Pal coordinates.
    from phase2.input import table
    source = pd.read_csv(ROOT/"pal_genes.tsv",sep="\t")
    mapping = table("crosswalk/atlas_features.tsv.gz")
    ambiguous = set(source.loc[source.differences.gt(0),"ensembl_id"])
    blocklist = set(mapping.loc[mapping.source_id.isin(ambiguous),"reference_symbol"])-{""}
    for name in ["nmf_loadings","nmf_panels","trajectory_genes","bridge_features"]:
        data = pd.read_csv(ROOT/"primary"/(name+".tsv"),sep="\t")
        require(not blocklist.intersection(data.astype(str).to_numpy().ravel()),
                f"Feature with source discrepancies found in {name}")
    expected = read_json(REFERENCE/"fingerprints.json")
    actual = inventory()
    diffs = sorted(k for k in set(expected)|set(actual) if expected.get(k)!=actual.get(k))
    require(not diffs and len(expected)>0, f"Changed Phase 2 files, inspect before reporting: {diffs}")
    require(summarize()==read_json(REFERENCE/"summary.json"),"Clinical coverage or cohort summary changed")
    for key in ["nmf_weights.tsv","nmf_stability.tsv","bridge_features.tsv","bridge_contrasts.tsv"]:
        require(fingerprint(ROOT/"primary"/key)==fingerprint(REFERENCE/key),f"Stale public table {key}")
    print(f"Verified {len(expected)} Phase 2 tables and reports, all cohort checks and public summaries.")


if __name__=="__main__":
    check()
