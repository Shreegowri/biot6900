"""Held-out Wu measurement study. Each paired tumor is one statistical unit."""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata


DRAWS = 10_000
EXPECTED = {1: 19, 20: 17, 50: 15}
VARS = ["bulk_nmf", "bulk_marker", "caf_nmf", "caf_marker", "caf_fraction",
        "bulk_pan", "bulk_pan_no_lum"]
SCORES = ["nmf_score", "marker_score"]


def require(test, message):
    if not test:
        raise ValueError(message)


def key(df, name):
    values = df[name]
    require(values.is_unique and values.notna().all() and values.astype(str).str.strip().ne("").all(),
            f"Duplicate or missing {name}")


def assemble(samples, cells, bulk):
    """Check every deposited case and join only by exact audited sample IDs."""
    for col in ["sample_id", "case_id", "gsm", "biosample"]:
        key(samples, col)
    key(cells, "cell_id")
    key(bulk, "sample_id")
    require(samples.bulk_matched.dtype == bool and samples.naive_paired.dtype == bool
            and cells.is_caf.dtype == bool, "Expected genuine boolean flags")
    require(samples.treatment_status.isin(["Naïve", "Treated"]).all()
            and samples.naive_paired.eq(samples.bulk_matched & samples.treatment_status.eq("Naïve")).all(),
            "Unreconciled therapy or pair status")
    require(set(cells.sample_id) == set(samples.sample_id)
            and set(bulk.sample_id) == set(samples.loc[samples.bulk_matched, "sample_id"]),
            "Unexpected sample set")
    require(cells.cell_id.str.split("_", n=1).str[0].eq(cells.sample_id).all(),
            "Cell prefix differs from sample ID")
    require(cells.celltype_major.notna().all()
            and cells.is_caf.eq(cells.celltype_major.eq("CAFs")).all(), "Altered CAF label")
    for table, cols in [(cells, SCORES), (bulk, [*SCORES, "pan_score", "pan_no_lum_score"])]:
        require(np.isfinite(table[cols + ["depth"]].to_numpy(float)).all()
                and (table.depth > 0).all(), "Invalid score or depth")
    observed = cells.groupby("sample_id", observed=True).agg(
        n_cells=("cell_id", "size"), n_caf=("is_caf", "sum"))
    counts = samples.set_index("sample_id").loc[observed.index, ["n_cells", "n_caf"]]
    require(np.array_equal(observed.to_numpy(), counts.to_numpy()), "Cell denominators changed")

    eligible = samples.loc[samples.naive_paired, ["sample_id", "case_id", "n_cells", "n_caf"]].copy()
    require((eligible.n_caf > 0).all(), "Paired tumor without CAF measurements")
    eligible["caf_fraction"] = eligible.n_caf / eligible.n_cells
    caf = (cells.loc[cells.is_caf].groupby("sample_id", observed=True)[SCORES].mean()
           .rename(columns=dict(nmf_score="caf_nmf", marker_score="caf_marker")))
    assays = bulk[["sample_id", *SCORES, "pan_score", "pan_no_lum_score"]].rename(columns={
        "nmf_score": "bulk_nmf", "marker_score": "bulk_marker", "pan_score": "bulk_pan",
        "pan_no_lum_score": "bulk_pan_no_lum"})
    paired = eligible.merge(caf, on="sample_id", how="left", validate="1:1").merge(
        assays, on="sample_id", how="left", validate="1:1")
    require(len(paired) == len(eligible) and np.isfinite(paired[VARS].to_numpy(float)).all(),
            "Incomplete paired scores")
    return paired.sort_values("sample_id").reset_index(drop=True)


def dot(x, y):
    return np.sum(x * y, axis=1)


def correlate(x, y):
    """Pearson for already centered rank vectors, one estimate per resample."""
    xx, yy = dot(x, x), dot(y, y)
    good = (xx > 1e-20) & (yy > 1e-20)
    result = np.divide(dot(x, y), np.sqrt(xx * yy), where=good, out=np.full(len(xx), np.nan))
    return np.clip(result, -1.0, 1.0)


def residual(x, z):
    zz = dot(z, z)
    slope = np.divide(dot(x, z), zz, where=zz > 1e-20, out=np.full(len(zz), np.nan))
    return x - slope[:, None] * z


def partial(x, y, z):
    return correlate(residual(x, z), residual(y, z))


def statistics(values):
    """Rerank all seven columns within each draw. Shape is draws × tumors × variables."""
    require(values.ndim == 3 and values.shape[2] == len(VARS)
            and np.isfinite(values).all(), "Invalid measurements or axes")
    ranks = rankdata(values, method="average", axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    bn, bm, cn, cm, fraction, pan, restricted_pan = ranks.transpose(2, 0, 1)
    scores = {}
    for name, x, y in [("nmf", bn, cn), ("marker", bm, cm)]:
        bulk_caf = correlate(x, y)
        bulk_abundance = correlate(x, fraction)
        scores[name] = {
            "bulk_caf": bulk_caf,
            "bulk_abundance": bulk_abundance,
            "caf_abundance": correlate(y, fraction),
            "partial_bulk_caf": partial(x, y, fraction),
            "partial_pan": partial(x, y, pan),
            "partial_pan_no_lum": partial(x, y, restricted_pan),
            "state_minus_abundance": bulk_caf - bulk_abundance,
        }
    scores["nmf_minus_marker"] = {
        k: v - scores["marker"][k] for k, v in scores["nmf"].items()
    }
    scores["nmf_vs_fixed_reference"] = {
        "bulk_caf": correlate(bn, cm), "partial_bulk_caf": partial(bn, cm, fraction)}
    scores["common_reference_difference"] = {
        k: v - scores["marker"][k] for k, v in scores["nmf_vs_fixed_reference"].items()
    }
    scores["pan"] = {"proxy_abundance": correlate(pan, fraction)}
    scores["pan_no_lum"] = {"proxy_abundance": correlate(restricted_pan, fraction)}
    return {(label, metric): result for label, d in scores.items() for metric, result in d.items()}


def summarize(paired, minimum, draws=DRAWS):
    """Return paired percentile intervals and leave-one-out changes without refitting a panel."""
    subset = paired.loc[paired.n_caf >= minimum].sort_values("sample_id")
    key(subset, "sample_id")
    key(subset, "case_id")
    n = len(subset)
    require(n >= 5 and draws > 0, "Too few paired patients or draws")
    ids = subset.sample_id.to_numpy()
    x = subset[VARS].to_numpy(float)
    rng = np.random.default_rng(31000 + minimum)
    sampled = rng.integers(n, size=(draws, n))
    omitted = np.where(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)
    # The same row indices apply to both assays, both signatures and every covariate.
    observed = statistics(x[None, ...])
    bootstrap = statistics(x[sampled])
    influence = statistics(x[omitted])
    intervals, loo = [], []
    for (name, metric), vals in observed.items():
        definition = dict(min_cafs=minimum, n=n, comparison=name, metric=metric)
        estimate = vals[0]
        replicates = bootstrap[name, metric]
        valid = replicates[np.isfinite(replicates)]
        lo, hi = (np.quantile(valid, [.025, .975], method="linear")
                  if len(valid) else (np.nan, np.nan))
        left = influence[name, metric]
        delta = left - estimate
        changed = np.isfinite(delta)
        valid_loo = left[np.isfinite(left)]
        index = int(np.nanargmax(np.abs(delta))) if changed.any() else None
        intervals.append(dict(
            **definition, estimate=estimate, lo=lo, hi=hi, valid_bootstrap=len(valid), draws=draws,
            loo_valid=len(valid_loo), loo_min=valid_loo.min() if len(valid_loo) else np.nan,
            loo_max=valid_loo.max() if len(valid_loo) else np.nan,
            loo_max_abs_change=abs(delta[index]) if index is not None else np.nan,
            loo_influential=ids[index] if index is not None else "",
            loo_sign_reversals=int((left * estimate < 0).sum()) if changed.any() else np.nan))
        for sample, value, shift in zip(ids, left, delta, strict=True):
            loo.append(dict(**definition, omitted=sample, retained=n - 1, estimate=value, change=shift))
    return pd.DataFrame(intervals), pd.DataFrame(loo)


def run():
    from phase3.base import load, OUT

    samples, cells, bulk = load("samples"), load("cells"), load("bulk")
    require((len(samples), len(cells), len(bulk)) == (26, 100064, 24), "Unexpected source sizes")
    pairs = assemble(samples, cells, bulk)
    by_cutoff = {k: int((pairs.n_caf >= k).sum()) for k in EXPECTED}
    require(by_cutoff == EXPECTED, "Unexpected analysis population")

    runs = [summarize(pairs, k) for k in EXPECTED]
    estimates = pd.concat([x[0] for x in runs], ignore_index=True)
    influence = pd.concat([x[1] for x in runs], ignore_index=True)
    require(not estimates.duplicated(["min_cafs", "comparison", "metric"]).any()
            and len(influence) == estimates.n.sum()
            and not influence.duplicated(["min_cafs", "comparison", "metric", "omitted"]).any(),
            "Mismatched estimate and influence rows")
    for result, suffix in [(pairs, "tumors"), (estimates, "correlations"), (influence, "influence")]:
        result.to_csv(OUT / f"paired_{suffix}.tsv", sep="\t", index=False, lineterminator="\n")
    focus = estimates[estimates.metric.eq("partial_bulk_caf")]
    report = {
        "original_tumors": len(samples), "paired": len(bulk),
        "excluded_previously_treated": len(bulk) - len(pairs),
        "untreated": len(pairs), "patients_by_min_cafs": by_cutoff,
        "draws": DRAWS, "seed_by_min_cafs": {k: 31000 + k for k in EXPECTED},
        "within_caf_definition": "Mean cell score for Wu author CAFs",
        "abundance_definition": "Author CAFs divided by all captured cells for that tumor",
        "primary": {"comparison": "nmf", "metric": "partial_bulk_caf", "min_cafs": 1},
        "abundance_adjusted": json.loads(focus.to_json(orient="records", double_precision=15)),
        "results": "paired_correlations.tsv", "influence": "paired_influence.tsv",
        "data": "paired_tumors.tsv",
    }
    (OUT / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf8")
    print(focus[["min_cafs", "n", "comparison", "estimate", "lo", "hi"]].to_string(index=False))


if __name__ == "__main__":
    run()
