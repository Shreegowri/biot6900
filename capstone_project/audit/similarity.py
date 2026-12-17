"""Within-study microarray similarity for blinded identity QC, never for prediction."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit import hatzis, ispy

ROOT = hatzis.ROOT
THRESHOLD = 0.80  # Descriptive review rule, selected after the first unlabeled I-SPY2 inspection.
FIELDS = ["study", "profile_a", "profile_b", "patient_a", "patient_b",
          "same_recorded_patient", "same_platform", "centered_pearson"]


def identifiers(path: Path, key: str, columns: list[str]) -> pd.DataFrame:
    """Read the minimum identity fields from the audited manifests."""
    table = pd.read_csv(path, sep="\t", usecols=[key, *columns], dtype=str, keep_default_na=False)
    hatzis.require(not table.eq("").any().any(), f"Incomplete identifiers in {path}")
    return table.set_index(key, verify_integrity=True)


def ispy_arrays():
    # Keep both platforms of the known repeat as a positive QC example.
    info = identifiers(ROOT / ispy.OUT / "profiles.tsv", "profile_id",
                       ["patient_id", "platform", "float64_le_sha256"])
    with gzip.open(ROOT / ispy.RAW / ispy.MATRIX, "rt", encoding="utf8") as handle:
        header = next(csv.reader(handle, delimiter="\t"))
        hatzis.require(len(header) == len(info) and set(header) == set(info.index),
                       "I-SPY2 profile header differs from the audited manifest")
        data = pd.read_csv(handle, sep="\t", index_col=0, header=None, keep_default_na=False,
                           na_values=["NA"], float_precision="round_trip")
    hatzis.require(data.shape == (19_134, len(header)) and data.index.is_unique,
                   "Unexpected I-SPY2 gene matrix")
    info = info.loc[header]
    values = data.to_numpy(dtype=np.float64)
    for col, digest in zip(values.T, info.float64_le_sha256, strict=True):
        calculated = hashlib.sha256(col.astype("<f8", copy=False).tobytes()).hexdigest()
        hatzis.require(calculated == digest, "I-SPY2 profile fingerprint mismatch")
    return info, values


def hatzis_arrays():
    info = identifiers(hatzis.OUTPUT / "patients.tsv", "geo_accession", ["patient_id"])
    info["platform"] = "GPL96"
    probes = identifiers(hatzis.OUTPUT / "probes.tsv", "probe_id", ["status"])
    # Skip the GEO annotation header entirely. The prior audit already verified
    # the parent/child expression values. Avoid parsing clinical characteristics.
    with gzip.open(hatzis.RAW / f"{hatzis.PARENT}_series_matrix.txt.gz", "rt", encoding="utf8") as f:
        for line in f:
            if line.strip() == "!series_matrix_table_begin":
                break
        else:
            raise ValueError("Hatzis table missing")
        data = pd.read_csv(f, sep="\t", index_col=0, nrows=hatzis.PROBES,
                           float_precision="round_trip")
    hatzis.require(data.index.is_unique and set(data.index) == set(probes.index),
                   "Hatzis probe mismatch")
    hatzis.require(data.columns.is_unique and set(data.columns) == set(info.index),
                   "Hatzis sample mismatch")
    # All biological probes can contribute to an array fingerprint, even when
    # they do not map uniquely to a current gene. Exclude array controls.
    biological = probes.index[probes.status.ne("control")]
    return info, data.loc[biological, info.index].to_numpy(dtype=np.float64)


def inspect_profiles(study, info, values):
    """Correlate columns over complete features after within-study gene centering."""
    hatzis.require(info.index.is_unique and values.shape[1] == len(info) >= 2,
                   "Unexpected profile IDs or dimensions")
    hatzis.require(not np.isinf(values).any(), "Infinite assay value")
    x = values[np.isfinite(values).all(axis=1)]
    hatzis.require(x.shape[0] >= 2, "Too few complete features")
    x -= x.mean(axis=1, keepdims=True)
    hatzis.require((np.ptp(x, axis=0) > 0).all(), "Undefined correlation for constant profile")
    a, b = np.triu_indices(len(info), k=1)
    r = np.corrcoef(x, rowvar=False)[a, b]
    hatzis.require(np.isfinite(r).all(), "Undefined similarity")
    patients = info.patient_id.to_numpy()
    platforms = info.platform.to_numpy()
    same = patients[a] == patients[b]
    review = r >= THRESHOLD
    rows = []
    for i in np.flatnonzero(review | same):
        u, v = a[i], b[i]
        rows.append([study, info.index[u], info.index[v], patients[u], patients[v], bool(same[i]),
                     bool(platforms[u] == platforms[v]), round(float(r[i]), 6)])
    unflagged = r[(~same) & (~review)]
    summary = {
        "profiles": len(info), "participant_labels": int(info.patient_id.nunique()),
        "features_input": values.shape[0], "features_complete": x.shape[0],
        "profile_pairs": len(r), "same_label_pairs": int(same.sum()),
        "different_label_pairs_for_review": int((review & ~same).sum()),
        "maximum_unflagged_r": round(float(unflagged.max()), 6) if len(unflagged) else None,
        "maximum_r": round(float(r.max()), 6),
    }
    return summary, rows


def main():
    report = {
        "rule": "Review centered Pearson r >= 0.80 or shared patient ID within study",
        "threshold_selected_after_unlabeled_inspection": True,
        "interpretation": "Similarity alone cannot establish shared identity. No exclusions or merges.",
        "datasets": {},
    }
    flags = []
    for study, load_data in [("GSE194040", ispy_arrays), (hatzis.PARENT, hatzis_arrays)]:
        summary, rows = inspect_profiles(study, *load_data())
        report["datasets"][study] = summary
        flags.extend(rows)
    out = ROOT / "data/derived/similarity"
    out.mkdir(parents=True, exist_ok=True)
    report_file = ROOT / "reports/similarity.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flags, columns=FIELDS).to_csv(out / "flags.tsv", index=False, sep="\t",
                                               float_format="%.6f", lineterminator="\n")
    report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(f"Within-study expression QC produced {len(flags)} review pairs including known repeats.")


if __name__ == "__main__":
    main()
