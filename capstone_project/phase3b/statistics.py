"""Frozen Phase 3B contrast. No fitting, tuning or inference across individual spots.

Input rows must already be linked to direct histology and QC-filtered by the
caller. The ST_TNBC_ID column is supplied as sample_id. It is a specimen ID.
There is deliberately no inferred sample-to-person mapping.
"""
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import binomtest


IDS = ("sample_id", "section_id", "spot_id")
SCORES = ("nmf_score", "marker_score", "pan_score", "pan_no_lum_score",
          "epithelial_score", "LRRC15", "FAP")
METRICS = (*SCORES, "log_depth")
MIN_SPOTS = 10
PUBLISHED_SPECIMENS = 94
PUBLISHED_PEOPLE = 92
MAX_EXCESS = PUBLISHED_SPECIMENS - PUBLISHED_PEOPLE


def _validate(frame):
    numeric = ("stromal_fraction", "tumor_fraction", "depth", *SCORES)
    cols = [*IDS, *numeric]
    if not frame.columns.is_unique or not set(cols).issubset(frame.columns):
        raise ValueError("Missing or repeated spatial fields")
    data = frame.loc[:, cols].copy()
    for key in IDS:
        if not all(isinstance(x, str) and x and x.strip() == x for x in data[key]):
            raise ValueError(f"Missing, padded or non-string {key}")
    if data.duplicated(["section_id", "spot_id"]).any():
        raise ValueError("Repeated section-spot key")
    if data.groupby("section_id", observed=True).sample_id.nunique().gt(1).any():
        raise ValueError("One section assigned to multiple specimens")
    if data.groupby("sample_id", observed=True).section_id.nunique().gt(1).any():
        raise ValueError("Require one directly annotated section per specimen")
    if data.empty:
        return data
    for name in numeric:
        # Retain the full six-gene control or mark the entire specimen's control unavailable.
        if name == "epithelial_score" and data[name].isna().any():
            missing = data[name].isna().groupby(data.sample_id)
            if not missing.any().equals(missing.all()):
                raise ValueError("Partial epithelial control within a specimen")
            if not np.isfinite(data[name].dropna()).all() or data[name].dropna().lt(0).any():
                raise ValueError("Invalid epithelial control")
            continue
        if (not pd.api.types.is_numeric_dtype(data[name]) or pd.api.types.is_bool_dtype(data[name])
                or data[name].isna().any()):
            raise ValueError(f"Invalid spatial field {name}")
        values = data[name].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid spatial values {name}")
    if data.depth.le(0).any():
        raise ValueError("Nonpositive target-free library")
    if (data.stromal_fraction.gt(1).any() or data.tumor_fraction.gt(1).any()
            or (data.stromal_fraction + data.tumor_fraction).gt(1 + 1e-10).any()):
        raise ValueError("Invalid or overlapping histology fractions")
    if data.sample_id.nunique() > PUBLISHED_SPECIMENS:
        raise ValueError("Exceeds published specimen count")
    data["log_depth"] = np.log1p(data.depth.to_numpy(dtype=float))
    return data.sort_values(list(IDS), ignore_index=True)


def _adjusted(group, stroma):
    """A descriptive within-section coefficient only, with no spot-level SE."""
    controls = group[["pan_no_lum_score", "log_depth"]].to_numpy(dtype=float, copy=True)
    controls -= controls.mean(axis=0)
    design = np.column_stack((np.ones(len(group)), stroma.astype(float), controls))
    coefficients, _, rank, _ = np.linalg.lstsq(design, group.nmf_score.to_numpy(dtype=float), rcond=None)
    if rank != design.shape[1] or not np.isfinite(coefficients).all():
        return np.nan, "rank_deficient"
    return float(coefficients[1]), "ok"


def _specimen(sample_id, group):
    stroma = group.stromal_fraction.ge(0.5).to_numpy()
    tumor = group.tumor_fraction.ge(0.5).to_numpy()
    both = stroma & tumor
    neither = ~(stroma | tumor)
    stroma &= ~both
    tumor &= ~both
    excluded = [name for name, mask in [("stroma", stroma), ("tumor", tumor)] if mask.sum() < MIN_SPOTS]
    row = dict(sample_id=sample_id, section_id=group.section_id.iat[0], eligible=not excluded,
               reason="insufficient_" + "_and_".join(excluded) if excluded else "eligible",
               n_spots=len(group), n_stroma=int(stroma.sum()), n_tumor=int(tumor.sum()),
               n_ties=int(both.sum()), n_mixed=int(neither.sum()))
    for metric in METRICS:
        values = group[metric].to_numpy(dtype=float)
        a = float(np.mean(values[stroma])) if stroma.any() else np.nan
        b = float(np.mean(values[tumor])) if tumor.any() else np.nan
        row["stroma_" + metric] = a
        row["tumor_" + metric] = b
        row["delta_" + metric] = a - b if not excluded else np.nan
    if excluded:
        row.update(adjusted_nmf=np.nan, adjusted_status="ineligible")
    else:
        use = stroma | tumor
        coefficient, status = _adjusted(group.loc[use], stroma[use])
        row.update(adjusted_nmf=coefficient, adjusted_status=status)
    return row


def _describe(values):
    values = np.asarray(values, dtype=float)
    out = dict(n=len(values), positive=int((values > 0).sum()), negative=int((values < 0).sum()),
               ties=int((values == 0).sum()), q1=None, median=None, q3=None)
    if values.size:
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        out.update(q1=float(q1), median=float(median), q3=float(q3))
    return out


def sensitivity(values):
    """Exact sign sensitivity for all possible removals of up to two records.

    Deletions with the same counts of positive, negative and zero contrasts give
    exactly the same binomial calculation. Their multiplicity is recorded.
    This does not reconstruct patient medians or identify the repeated samples.
    """
    vals = np.asarray(values, dtype=float)
    if vals.ndim != 1 or not np.isfinite(vals).all() or len(vals) > PUBLISHED_SPECIMENS:
        raise ValueError("Invalid specimen differences for the published cohort")
    stats = _describe(vals)
    pos, neg, zero = (stats[k] for k in ("positive", "negative", "ties"))
    # If all 94 samples qualified, retaining 94 or 93 is not a defensible
    # independent-person count. Keep those scenarios visible as diagnostics only.
    minimum = max(0, len(vals) - PUBLISHED_PEOPLE)
    cases = []
    for p in range(min(pos, MAX_EXCESS) + 1):
        for n in range(min(neg, MAX_EXCESS - p) + 1):
            for z in range(min(zero, MAX_EXCESS - p - n) + 1):
                remove = p + n + z
                retained = pos - p + neg - n
                row = dict(removed=remove, dropped_positive=p, dropped_negative=n, dropped_ties=z,
                           count_compatible=remove >= minimum, nonzero=retained,
                           positive=pos - p, ties=zero - z,
                           multiplicity=comb(pos, p) * comb(neg, n) * comb(zero, z),
                           fraction=None, p_value=None, ci_low=None, ci_high=None)
                if retained:
                    test = binomtest(pos - p, retained, p=0.5, alternative="two-sided")
                    interval = test.proportion_ci(confidence_level=0.95, method="exact")
                    row.update(fraction=float(test.statistic), p_value=float(test.pvalue),
                               ci_low=float(interval.low), ci_high=float(interval.high))
                cases.append(row)
    result = dict(status="sensitivity_only_no_patient_key", method="representative_specimen_sign",
                  max_excess=MAX_EXCESS, minimum_excess_for_size=minimum,
                  scenarios=cases, subset_count=sum(x["multiplicity"] for x in cases),
                  p_max=None, ci_low=None, ci_high=None, fraction_min=None, fraction_max=None)
    if not len(vals) or any(row["nonzero"] == 0 for row in cases):
        result["status"] = "no_nonzero_comparison_in_at_least_one_scenario"
    else:
        # Envelope over all scenarios as prespecified, including unadjusted ones.
        result.update(p_max=max(r["p_value"] for r in cases),
                      ci_low=min(r["ci_low"] for r in cases), ci_high=max(r["ci_high"] for r in cases),
                      fraction_min=min(r["fraction"] for r in cases),
                      fraction_max=max(r["fraction"] for r in cases))
    return result


def analyze(frame):
    """Return one row per specimen and a JSON-safe summary without reading files."""
    data = _validate(frame)
    columns = ["sample_id", "section_id", "eligible", "reason", "n_spots", "n_stroma", "n_tumor",
               "n_ties", "n_mixed", *[prefix + name for name in METRICS
                                       for prefix in ("stroma_", "tumor_", "delta_")],
               "adjusted_nmf", "adjusted_status"]
    table = pd.DataFrame([_specimen(k, g) for k, g in data.groupby("sample_id", observed=True)],
                         columns=columns)
    valid = table.loc[table.eligible.eq(True)]
    metrics = {k: _describe(valid["delta_" + k].dropna()) for k in METRICS}
    metrics["adjusted_nmf"] = _describe(valid.adjusted_nmf.dropna())
    summary = dict(specimens=len(table), eligible=len(valid), unit="specimen",
                   verified_patient_key=False, direction="stroma_minus_tumor",
                   exclusions=table.loc[~table.eligible.eq(True), "reason"].value_counts().to_dict(),
                   adjusted_status=valid.adjusted_status.value_counts().to_dict(),
                   metrics=metrics, sensitivity=sensitivity(valid.delta_nmf_score))
    return table, summary
