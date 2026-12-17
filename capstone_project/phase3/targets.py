"""Donor-level Wu single-cell expression and target prioritization. No patient outcomes."""
import json

import numpy as np
import pandas as pd


TARGETS = ("LRRC15", "FAP")
SCORES = ("nmf_score", "marker_score")
OTHER = ("B-cells", "Cancer Epithelial", "Endothelial", "Myeloid", "Normal Epithelial",
         "PVL", "Plasmablasts", "T-cells")
CAF_TYPES = ("CAFs MSC iCAF-like", "CAFs myCAF-like")
SEED = 3107
N_RESAMPLES = 10000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cohort(cells, samples):
    """Select on specimen treatment status only. Verify complete IDs and assay invariants."""
    require(cells.cell_id.is_unique and samples.sample_id.is_unique, "Nonunique donor or cell ID")
    require(set(cells.sample_id) == set(samples.sample_id) and
            cells.cell_id.str.split("_", n=1).str[0].eq(cells.sample_id).all(),
            "Different cell and donor rosters")
    require(len(samples) == 26 and samples.treatment_status.isin(["Naïve", "Treated"]).all(),
            "Missing or unrecognized treatment status")
    sample = samples[samples.treatment_status.eq("Naïve")].set_index("sample_id").sort_index()
    require(len(sample) == 21 and {"CID44991", "CID45171"} <= set(sample.index),
            "Unexpected untreated cohort")
    fields = ["cell_id", "sample_id", "celltype_major", "celltype_minor", "is_caf",
              "subtype", "matrix_counts", "matrix_features", "depth", *TARGETS, *SCORES,
              *[g + "_counts" for g in TARGETS]]
    d = cells.loc[cells.sample_id.isin(sample.index), fields].copy()
    require(d.notna().all().all(), "Missing cell metadata or score")
    require(d.is_caf.dtype == bool and d.is_caf.equals(d.celltype_major.eq("CAFs")),
            "Changed CAF definition")
    require(set(d.celltype_major) == {"CAFs", *OTHER} and
            set(d.loc[d.is_caf, "celltype_minor"]) == set(CAF_TYPES),
            "Unrecognized author labels")
    require(d.subtype.eq(d.sample_id.map(sample.sc_subtype)).all(), "Inconsistent subtype")
    n = d.groupby("sample_id", observed=True).is_caf.agg(["size", "sum"]).reindex(sample.index)
    require(n["size"].eq(sample.n_cells).all() and n["sum"].eq(sample.n_caf).all()
            and (n["sum"] >= 20).sum() == 19 and (n["sum"] >= 50).sum() == 16,
            "Lost cells after treatment filtering")
    require(d.depth.gt(0).all() and (d.depth + d.FAP_counts + d.LRRC15_counts).eq(d.matrix_counts).all(),
            "Target-free depth mismatch")
    require(np.isfinite(d[[*SCORES, *TARGETS]]).all().all(), "Nonfinite expression")
    for gene in TARGETS:
        counts = d[gene + "_counts"]
        require(counts.ge(0).all() and (counts % 1 == 0).all(), "Invalid target counts")
        require(np.allclose(d[gene], np.log1p(10000 * counts / d.depth), atol=1e-8, rtol=1e-6),
                "Incorrect expression scale")
    return d.sort_values(["sample_id", "cell_id"]).reset_index(drop=True)


def group_metrics(d, group):
    """One group within a donor. Include zero cells as an explicit missing measurement."""
    base = {
        "group": group, "n_cells": len(d), "median_depth": d.depth.median(),
        "median_genes": d.matrix_features.median(),
    }
    for marker in TARGETS:
        counts = d[marker + "_counts"]
        yield {**base, "marker": marker, "detected": int(counts.gt(0).sum()),
               "detection": counts.gt(0).mean(), "detection_two": counts.ge(2).mean(),
               "mean_log": d[marker].mean()}
    for score in SCORES:
        yield {**base, "marker": score, "score_mean": d[score].mean()}


def overlap_weights(left_depth, right_depth):
    """Return donor-specific weights giving exactly the same depth-bin mix on each side."""
    def bins(values):
        require(np.isfinite(values).all() and (values > 0).all(), "Depth must be positive")
        return np.floor(np.log(values) / np.log(1.25)).astype(int)

    x, y = bins(np.asarray(left_depth)), bins(np.asarray(right_depth))
    levels, codes = np.unique(np.concatenate([x, y]), return_inverse=True)
    i, j = codes[:len(x)], codes[len(x):]
    a, b = np.bincount(i, minlength=len(levels)), np.bincount(j, minlength=len(levels))
    overlap = np.minimum(a, b)
    mass = int(overlap.sum())
    weights = overlap / max(mass, 1)
    return weights[i] / a[i], weights[j] / b[j], mass


def values(d, marker):
    out = {"log2_depth": np.log2(d.depth.to_numpy(float))}
    if marker in TARGETS:
        counts = d[marker + "_counts"].to_numpy()
        out.update(detection=(counts > 0).astype(float), two=(counts >= 2).astype(float),
                   log=d[marker].to_numpy(float))
    else:
        out.update(score=d[marker].to_numpy(float))
    return out


def contrast(left, right, marker, eligible):
    """Unadjusted and common-depth contrasts on the same two donor-specific populations."""
    wl, wr, mass = overlap_weights(left.depth, right.depth)
    adjusted = bool(eligible and mass >= 5)
    out = {"marker": marker, "eligible": bool(eligible), "adjusted_eligible": adjusted,
           "overlap": mass}
    a, b = values(left, marker), values(right, marker)
    for name in a:
        l, r = a[name], b[name]
        out["left_" + name] = l.mean() if len(l) else np.nan
        out["right_" + name] = r.mean() if len(r) else np.nan
        out[name + "_delta"] = float(l.mean() - r.mean()) if eligible else np.nan
        # Equal rates can differ at machine precision when bin weights repeat.
        delta = float(wl @ l - wr @ r) if adjusted else np.nan
        out["adjusted_" + name + "_delta"] = 0.0 if abs(delta) < 1e-14 else delta
    return out


def donor_tables(d):
    coverage, groups, specificity, state = [], [], [], []
    for donor, block in d.groupby("sample_id", observed=True, sort=True):
        caf, other = block[block.is_caf], block[~block.is_caf]
        key = {"sample_id": donor, "subtype": block.subtype.iloc[0], "n_caf": len(caf)}
        for gene in TARGETS:
            col = gene + "_counts"
            n = int(caf[col].gt(0).sum())
            total = int(block[col].gt(0).sum())
            coverage.append({**key, "marker": gene, "cells": len(block), "caf_fraction": len(caf)/len(block),
                             "detected_cafs": n, "detected_all": total,
                             "detection": n / len(caf) if len(caf) else np.nan,
                             "detection_two": caf[col].ge(2).mean(),
                             "covered": bool(n >= 3 and 20 * n >= len(caf)),
                             "caf_share_detected": n / total if total else np.nan})
        comparisons = {"non_CAF": other, **{k: other[other.celltype_major.eq(k)] for k in OTHER}}
        all_groups = {"CAFs": caf, **comparisons, **{k: caf[caf.celltype_minor.eq(k)] for k in CAF_TYPES}}
        for group, cells in all_groups.items():
            groups.extend({**key, **row} for row in group_metrics(cells, group))
        for group, cells in comparisons.items():
            for marker in (*TARGETS, *SCORES):
                specificity.append({**key, "comparator": group, "n_other": len(cells),
                                    **contrast(caf, cells, marker, len(caf) >= 20 and len(cells) >= 20)})
        for score in SCORES:
            split = caf[score].median()
            high, low = caf[caf[score] > split], caf[caf[score] <= split]
            eligible = len(caf) >= 20 and min(len(high), len(low)) >= 5
            for marker in TARGETS:
                state.append({**key, "score": score, "score_median": split,
                              "n_high": len(high), "n_low": len(low),
                              **contrast(high, low, marker, eligible)})
    return tuple(pd.DataFrame(x) for x in (coverage, groups, specificity, state))


def summarize(values):
    """Resample complete donor differences. Suppress the interval for n<5 donors."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    lo, hi = np.nan, np.nan
    if len(x) >= 5:
        draws = np.random.default_rng(SEED).choice(x, (N_RESAMPLES, len(x)), replace=True)
        lo, hi = np.quantile(np.median(draws, axis=1), [.025, .975])
    return {"donors": len(x), "median": float(np.median(x)) if len(x) else np.nan,
            "lower": lo, "upper": hi, "positive": int((x > 0).sum()),
            "ties": int((x == 0).sum()), "negative": int((x < 0).sum())}


def summaries(specificity, state):
    rows = []
    for name, frame, by in [("specificity", specificity, "comparator"), ("state", state, "score")]:
        for (marker, label), d in frame.groupby(["marker", by], observed=True, sort=True):
            require(d.sample_id.is_unique, "Donor repeated in bootstrap")
            for minimum in [20, 50]:
                for col in d:
                    if not col.endswith("_delta"):
                        continue
                    if "score_delta" in col and marker in TARGETS:
                        continue
                    if marker in SCORES and not col.endswith(("score_delta", "log2_depth_delta")):
                        continue
                    estimates = summarize(d.loc[d.n_caf >= minimum, col])
                    rows.append({"analysis": name, "marker": marker, "comparison": label,
                                 "min_caf": minimum, "metric": col, **estimates})
    return pd.DataFrame(rows)


def priority(coverage, summary, gene):
    c = coverage[(coverage.marker == gene) & (coverage.n_caf >= 20)]
    require(c.sample_id.is_unique and len(c) > 0, "Invalid coverage denominator")
    checks = {"coverage": bool(2 * c.covered.sum() >= len(c))}
    main = summary[(summary.min_caf == 20) & (summary.marker == gene)]

    def criterion(label, adjusted):
        metric = "adjusted_detection_delta" if adjusted else "detection_delta"
        hit = main[(main.metric == metric) & (main.comparison == label)]
        require(len(hit) == 1, "Nonunique prioritization contrast")
        n, p = int(hit.donors.iloc[0]), int(hit.positive.iloc[0])
        return (n >= 10 and 3 * p >= 2 * n) if adjusted else (n >= 8 and 2 * p > n)

    for group in ["non_CAF", "PVL", "Cancer Epithelial"]:
        checks[group] = criterion(group, group == "non_CAF")
    broad = all(checks.values())
    for score in SCORES:
        checks[score] = criterion(score, True)
    return {"main_donors": len(c), "covered": int(c.covered.sum()),
            "median_caf_detection": float(c.detection.median()),
            "donors_with_any_detected_cells": int(c.caf_share_detected.notna().sum()),
            "median_caf_share_detected": float(c.caf_share_detected.median()),
            "median_caf_fraction": float(c.caf_fraction.median()),
            "checks": checks, "broad_caf": broad, "remodeling_associated": all(checks.values())}


def main():
    from phase3.base import OUT, load
    d = cohort(load("cells"), load("samples"))
    coverage, groups, specificity, state = donor_tables(d)
    summary = summaries(specificity, state)
    subtypes = coverage[coverage.n_caf >= 20].groupby(["marker", "subtype"], observed=True).agg(
        donors=("sample_id", "nunique"), covered=("covered", "sum"),
        median_caf_detection=("detection", "median"), median_caf_count=("n_caf", "median")).reset_index()
    require(len(coverage) == 42 and len(groups) == 21*12*4 and len(specificity) == 21*9*4 and
            len(state) == 21*2*2, "Incomplete donor or group table")
    report = {"cells": len(d), "caf": int(d.is_caf.sum()), "donors": int(d.sample_id.nunique()),
              "bootstrap_draws": N_RESAMPLES, "seed": SEED,
              "targets": {gene: priority(coverage, summary, gene) for gene in TARGETS}}
    OUT.mkdir(parents=True, exist_ok=True)
    for key, frame in [("coverage", coverage), ("groups", groups), ("specificity", specificity),
                       ("state", state), ("summary", summary), ("subtypes", subtypes)]:
        frame.to_csv(OUT / f"targets_{key}.tsv", sep="\t", index=False,
                     float_format="%.12g", lineterminator="\n")
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    (OUT / "targets.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
