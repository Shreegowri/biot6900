"""Regenerate the public aggregate counts using only the audited local tables."""
import json
from pathlib import Path

import pandas as pd

FROZEN = Path("evidence/cohorts.json")


def read_table(key):
    return pd.read_csv(Path("data/derived") / (key + ".tsv"), sep="\t",
                       dtype=str, keep_default_na=False)


def unique(frame, key):
    if frame[key].eq("").any() or not frame[key].is_unique:
        raise ValueError(f"Invalid or repeated unit: {key}")


def flag(frame, key):
    if not set(frame[key]) <= {"True", "False"}:
        raise ValueError(f"Missing or ambiguous flag: {key}")
    return frame[key].eq("True")


def response(frame):
    unique(frame, "patient_id")
    if not set(frame.pcr) <= {"0", "1"}:
        raise ValueError("Unknown response in selected cohort")
    return dict(patients=len(frame), pcr=int(frame.pcr.eq("1").sum()),
                non_pcr=int(frame.pcr.eq("0").sum()))


def depth(frame):
    both = frame.col11a1.gt(0) & frame.pi16.gt(0)
    return dict(groups=len(frame), cells=int(frame.cells.sum()), caf=int(frame.caf.sum()),
                both_states=int(both.sum()),
                by_minimum_caf={str(k): dict(groups=int(frame.caf.ge(k).sum()),
                                              both_states=int((frame.caf.ge(k) & both).sum()))
                                for k in [1, 20, 50, 100]})


def summarize():
    timing = read_table("atlas/timing")
    disc = timing[flag(timing, "conservative_discovery")].copy()
    if (disc.batch.str.startswith(("wu_", "qian_")).any()
            or not disc.timing.eq("treatment-naive").all()
            or flag(disc, "known_m1").any()
            or not disc.role.eq("candidate_discovery").all()
            or disc.groupby("patient_id").batch.nunique().gt(1).any()):
        raise ValueError("Discovery set contains unexpected patient groups")
    counts = ["cells", "caf", "col11a1", "pi16"]
    disc[counts] = disc[counts].astype("int64")
    donors = disc.groupby(["batch", "patient_id"])[counts].sum()
    wu = read_table("wu/samples")
    unique(wu, "case_id")
    paired = wu[flag(wu, "naive_paired")]
    clinical = read_table("ispy/patients")
    if not flag(clinical, "primary").all():
        raise ValueError("Extra trial profile")
    second = read_table("hatzis/patients")
    unique(second, "patient_id")
    main = flag(second, "preop_replication")
    extra = flag(second, "mixed_timing_sensitivity")
    if (main & extra).any() or not (main | extra).equals(second.clinical_filter.eq("eligible")):
        raise ValueError("Replication subsets are overlapping or incomplete")
    return {
        "discovery": depth(donors),
        "discovery_by_study": {k: depth(v) for k, v in donors.groupby(level="batch")},
        "wu_naive_pairs_by_minimum_caf": {str(k): int(paired.n_caf.astype(int).ge(k).sum())
                                           for k in [1, 20, 50, 100]},
        "ispy2": response(clinical),
        "ispy2_subgroups": {k: response(v) for k, v in clinical.groupby("subtype")},
        "hatzis_preop": response(second[main]),
        "hatzis_mixed_sensitivity": response(second[extra]),
    }


def check_cohorts():
    if summarize() != json.loads(FROZEN.read_text(encoding="utf8")):
        raise ValueError("Audited sample sizes differ from the released cohort table")
    print(f"All cohort sizes match {FROZEN}.")


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, sort_keys=True))
