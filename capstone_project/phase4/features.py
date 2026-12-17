"""Locked I-SPY2 cohort, pretreatment inputs and external score definitions.

This module never fits transforms or scores the expression data. Only the 955
profiles released by phase3.trial.cohort() can enter a Phase 4 design matrix.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit.atlas import require
from phase2.input import table
from phase2.verify import REFERENCE
from phase3.base import frozen_file
from phase3.trial import COLUMNS, LOCK, cohort

OUT = Path("work/phase4")
BINARY = ["hr", "her2", "mp"]
ARMS = ("MK-2206", "T-DM1_pertuzumab", "control", "ganetespib", "ganitumab",
        "neratinib", "pembrolizumab", "pertuzumab_trastuzumab", "trebananib",
        "veliparib_carboplatin")
DEMOGRAPHICS = ["age", "race", "ethnicity", "menopausal_status"]
META = ["pcr", "group", "arm", "platform", *BINARY, "subtype", *DEMOGRAPHICS, "adjustment"]
PANELS = {"proliferation": "proliferation", "immune": "immune",
          "fibroblast": "general_fibroblast", "nmf": "nmf_candidate", "fixed": "fixed_marker"}


def definitions(symbols):
    """Align the fingerprinted Phase 2 definitions to the exact frozen assay axis."""
    features = frozen_file("bridge_features.tsv")
    frozen_file("nmf_weights.tsv")  # Validate the bytes before round-trip float parsing.
    nmf = pd.read_csv(REFERENCE/"nmf_weights.tsv", sep="\t", float_precision="round_trip")
    genes = pd.Index(symbols, name="symbol")
    pairs = features[["gene", "source_symbol"]].drop_duplicates()
    require(genes.is_unique and set(genes) == set(features.gene) and len(genes) == 38
            and not set(genes) & {"FAP", "LRRC15"} and features.trial_unique.all()
            and pairs.gene.is_unique and pairs.source_symbol.is_unique
            and not features.duplicated(["panel", "gene"]).any(), "Invalid gene axis")
    weights = pd.DataFrame(0., index=genes, columns=[*PANELS, "no_lum"])
    for column, panel in PANELS.items():
        labels = features.loc[features.panel.eq(panel), "gene"].tolist()
        if column == "nmf":
            require(nmf.symbol.tolist() == labels and nmf.weight.gt(0).all(), "Invalid NMF mapping")
            weights.loc[labels, column] = nmf.weight.to_numpy()
        else:
            weights.loc[labels, column] = 1. / len(labels)
    pan = weights.index[weights.fibroblast.gt(0) & (weights.index != "LUM")]
    weights.loc[pan, "no_lum"] = 1. / len(pan)
    require(weights.gt(0).sum().tolist() == [5, 6, 6, 20, 13, 5]
            and np.allclose(weights.sum(), 1., rtol=0, atol=1e-14)
            and weights.iloc[:, :4].gt(0).any(axis=1).sum() == 36
            and weights.gt(0).any(axis=1).all(), "Invalid panel coverage")
    return weights


def split_groups(rows, flags):
    """Group connected components of eligible, distinct-ID, same-study flags.

    The key is only for partitioning and cluster resampling. Patients retain
    their separate rows, outcomes and contributions to evaluation.
    """
    ids = rows.index
    require(ids.is_unique and rows.profile_id.is_unique, "Ambiguous patient or assay")
    parent = dict(zip(ids, ids))

    def root(patient):
        while parent[patient] != patient:
            patient = parent[patient]
        return patient

    for f in flags.loc[flags.study.eq("GSE194040")].itertuples():
        a, b = f.patient_a, f.patient_b
        require(f.same_recorded_patient == str(a == b), "Flag identity disagreement")
        if a == b or a not in parent or b not in parent:
            continue
        require(rows.at[a, "profile_id"] == f.profile_a and rows.at[b, "profile_id"] == f.profile_b,
                "Flag does not match chosen profiles")
        lo, hi = sorted([root(a), root(b)])
        parent[hi] = lo
    return pd.Series([root(p) for p in ids], index=ids, name="group")


def attach(rows, records, flags):
    """Attach the endpoint and audit fields strictly by the locked patient/assay keys."""
    require(rows.index.is_unique and rows.index.is_monotonic_increasing
            and records.patient_id.is_unique and rows.index.isin(records.patient_id).all(),
            "Unexpected, repeated or missing patient key")
    matched = records.set_index("patient_id").loc[rows.index].copy()
    keys = COLUMNS[1:]
    require(matched[keys].equals(rows[keys]) and matched.primary.eq("True").all(),
            "Selected assay or baseline mismatch")
    require(matched.pcr.isin(["0", "1"]).all() and matched[BINARY].isin(["0", "1"]).all().all(),
            "Nonbinary or missing clinical label")
    sign = {"1": "+", "0": "-"}
    require(matched.subtype.eq("HR" + matched.hr.map(sign) + "/HER2" + matched.her2.map(sign)).all(),
            "Receptor subtype mismatch")
    matched["pcr"] = matched.pcr.astype(int)
    matched["age"] = pd.to_numeric(matched.age.replace("", np.nan), errors="raise").astype(float)
    require(np.isfinite(matched.age.dropna()).all(), "Nonfinite age")
    matched["group"] = split_groups(rows, flags)
    return matched[META]


def design(rows, expression):
    """Encode the trial's fixed arm vocabulary symmetrically. Never scale across patients."""
    require(rows.index.equals(expression.index) and rows.index.is_unique and expression.columns.is_unique
            and np.isfinite(expression.to_numpy()).all(), "Misaligned or incomplete assay")
    require(rows.arm.isin(ARMS).all() and rows[BINARY].isin(["0", "1"]).all().all(),
            "Unrecognized arm or biomarker")
    arms = pd.DataFrame({"arm_"+arm: rows.arm.eq(arm) for arm in ARMS}, index=rows.index)
    raw = pd.concat([rows[BINARY], arms, expression], axis=1, verify_integrity=True).astype(float)
    require(arms.sum(axis=1).eq(1).all(), "Invalid arm coding")
    return raw


def load():
    """Return (metadata by patient, unscaled inputs by patient, score weights by symbol)."""
    rows, expression = cohort()
    weights = definitions(expression.columns)
    raw = design(rows, expression)
    fields = COLUMNS + ["primary", "pcr", "subtype", *DEMOGRAPHICS, "adjustment"]
    meta = attach(rows, table("ispy/patients.tsv", fields), table("similarity/flags.tsv"))
    require(len(meta) == 955 and meta.index.equals(raw.index) and meta.group.nunique() == 953
            and set(meta.arm) == set(ARMS) and raw.shape == (955, 51), "Clinical release drift")
    return meta, raw, weights


def _counts(y):
    n = len(y)
    events = int(y.sum())
    return {"patients": n, "pcr": events, "non_pcr": n-events}


def summarize(meta, raw, weights):
    """Report aggregate support only. No expression-response association is computed."""
    lock = json.loads(LOCK.read_text(encoding="utf8"))
    require(meta.index.equals(raw.index) and raw.columns[13:].equals(weights.index),
            "Aggregate report axis mismatch")
    genes = raw.loc[:, weights.index]
    support = {name: set(weights.index[weights[name].gt(0)]) for name in weights}
    required = set.union(*(support[key] for key in ("proliferation", "immune", "fibroblast", "nmf")))
    require(len(required) == lock["distinct_required_genes"], "Coverage lock mismatch")
    strata = {}
    for field in ["subtype", "arm", "platform", "adjustment", *BINARY, *DEMOGRAPHICS]:
        label = meta[field]
        if field == "age":
            label = pd.cut(label, [-np.inf, 40, 50, 60, np.inf], right=False,
                           labels=["<40", "40-49", "50-59", ">=60"]).astype("object").fillna("")
        strata[field] = {key or "Missing": _counts(y) for key, y in meta.pcr.groupby(label)}
        require(sum(d["patients"] for d in strata[field].values()) == len(meta),
                "Missing subgroup assignments")
    by_arm = pd.crosstab(meta.arm, meta.platform)
    groups = meta.groupby("group")
    return {
        **_counts(meta.pcr), "prevalence": float(meta.pcr.mean()), "groups": meta.group.nunique(),
        "groups_by_size": {str(k): int(v) for k, v in groups.size().value_counts().items()},
        "groups_with_both_outcomes": int(groups.pcr.nunique().gt(1).sum()),
        "groups_spanning_arms": int(groups.arm.nunique().gt(1).sum()),
        "groups_spanning_platforms": int(groups.platform.nunique().gt(1).sum()),
        "identity_sha256": lock["identity_sha256"], "excluded_before_analysis": lock["baseline_excluded"],
        "missing": {key: int((meta[key].isna() | meta[key].eq("")).sum()) for key in META},
        "strata": strata, "arm_by_platform": by_arm.to_dict(orient="index"),
        "single_platform_arms": by_arm.index[by_arm.gt(0).sum(axis=1).eq(1)].tolist(),
        "adjustment_by_platform": pd.crosstab(meta.adjustment, meta.platform).to_dict(orient="index"),
        "raw_predictor_columns": raw.columns.tolist(), "missing_predictor_values": int(raw.isna().sum().sum()),
        "assay": {"distinct_required": len(required), "measured": genes.shape[1],
                  "distinct_vectors": len(genes.drop_duplicates()),
                  "fixed_only": sorted(support["fixed"] - required),
                  "genes_per_score": {k: len(v) for k, v in support.items()},
                  "overlaps": {a + " & " + b: sorted(support[a] & support[b])
                               for i, a in enumerate(weights) for b in weights.columns[i+1:]
                               if support[a] & support[b]}},
    }


def main():
    report = summarize(*load())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"cohort.json").write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n",
                                  encoding="utf8")
    print(f"{report['patients']} participants, {report['pcr']} responses, {report['groups']} groups.")


if __name__ == "__main__":
    main()
