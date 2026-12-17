"""Direct Bordet target RNA by pathology compartment. No subject-level inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit.atlas import require
from phase3.base import panels
from phase3b.paths import EVIDENCE, OUT as INPUT
from phase3b.spatial import measure
from phase3b.statistics import MAX_EXCESS, MIN_SPOTS
from phase3b.verify import validate


OUT = Path("work/phase6")
TARGETS = {"LRRC15": "HGNC:20818", "FAP": "HGNC:3590"}
IDS = ["sample_id", "section_id", "spot_id"]
FILES = ["wang_spots.tsv.gz", "wang_genes.tsv", "supplement_sections.tsv", "specimens.tsv"]


def _check_targets(raw, genes):
    """Source symbol, stable ID and full coverage in the actual measured columns."""
    require(raw.columns.is_unique and genes.symbol.is_unique and raw.spot_id.is_unique,
            "Repeated source symbol or spot")
    require(raw[IDS].notna().all().all() and raw[IDS].ne("").all().all(), "Unknown spatial unit")
    for gene, hgnc in TARGETS.items():
        row = genes.loc[genes.hgnc_id.eq(hgnc)]
        require(len(row) == 1 and row.symbol.item() == row.reference_symbol.item() == gene
                and row.one_to_one.item() and row.mapping.item() == "approved_symbol"
                and row.requested.item() and row.n_samples.item() == raw.sample_id.nunique(),
                "Missing or ambiguous target " + gene)
    x = raw[["total", *TARGETS]].to_numpy(dtype=float)
    require(np.isfinite(x).all() and (x >= 0).all() and np.equal(x, np.floor(x)).all(),
            "Incomplete or invalid target counts")
    depth = x[:, 0] - x[:, 1:].sum(axis=1)
    require((depth > 0).all(), "Nonpositive target-excluded library")
    return pd.Series(depth, index=raw.index)


def _regions(data):
    """Keep exclusive majority classes, with support determined blind to target signal."""
    require(data[IDS].notna().all().all() and data[IDS].ne("").all().all()
            and data.spot_id.is_unique and data.index.is_unique
            and data.groupby("sample_id").section_id.nunique().eq(1).all()
            and data.groupby("section_id").sample_id.nunique().eq(1).all(),
            "Unexpected section or spot identity")
    fractions = data[["stromal_fraction", "tumor_fraction"]].to_numpy(dtype=float)
    require(np.isfinite(fractions).all() and (fractions >= 0).all() and (fractions <= 1).all()
            and (fractions.sum(axis=1) <= 1 + 1e-10).all(), "Invalid tissue fractions")
    s, t = data.stromal_fraction.ge(.5), data.tumor_fraction.ge(.5)
    flow = pd.DataFrame(dict(n_spots=1, n_stroma=s & ~t, n_tumor=t & ~s,
                             n_ties=s & t, n_mixed=~(s | t)), index=data.index)
    flow = flow.groupby([data.sample_id, data.section_id]).sum()
    flow["eligible"] = flow[["n_stroma", "n_tumor"]].ge(MIN_SPOTS).all(axis=1)
    eligible = flow.index.get_level_values("sample_id")[flow.eligible]
    chosen = data.loc[data.sample_id.isin(eligible) & (s ^ t)].copy()
    chosen["stroma"] = s.loc[chosen.index]
    require(len(eligible) and chosen.sample_id.nunique() == len(eligible), "No eligible comparison")
    return chosen.sort_values(IDS), flow


def _support(data, count_column):
    detected = data[count_column].gt(0)
    return dict(spots=len(data), specimens=int(data.sample_id.nunique()),
                positive_spots=int(detected.sum()), molecules=int(data[count_column].sum()),
                positive_specimens=int(data.loc[detected, "sample_id"].nunique()))


def _pairs(eligible, gene):
    """One paired contrast per specimen. No testing on spots."""
    rows = []
    for sample_id, group in eligible.groupby("sample_id"):
        flag = group.stroma.to_numpy(dtype=bool)
        depth = group.depth.to_numpy(dtype=float)
        counts = group[gene + "_counts"].to_numpy(dtype=float)
        require(min(flag.sum(), (~flag).sum()) >= MIN_SPOTS and np.isfinite(depth).all()
                and (depth > 0).all() and np.isfinite(counts).all() and (counts >= 0).all()
                and (counts % 1 == 0).all(), "Invalid pair or target measurements")
        signal = np.log1p(10000 * counts / depth)
        np.testing.assert_allclose(signal, group[gene], rtol=1e-13, atol=1e-13)
        log_depth = np.log1p(depth)
        row = dict(sample_id=sample_id)
        for name, mask in (("stroma", flag), ("tumor", ~flag)):
            row[name + "_signal"] = signal[mask].mean()
            row[name + "_detected"] = (counts[mask] > 0).mean()
            row[name + "_rate"] = 10000 * counts[mask].sum() / depth[mask].sum()
            row[name + "_log_depth"] = log_depth[mask].mean()
        for field in ("signal", "detected", "rate", "log_depth"):
            row["delta_" + field] = row["stroma_" + field] - row["tumor_" + field]
        design = np.column_stack((np.ones(len(group)), flag, log_depth - log_depth.mean()))
        coef, _, rank, _ = np.linalg.lstsq(design, signal, rcond=None)
        row["adjusted"] = coef[1] if rank == design.shape[1] and np.isfinite(coef).all() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("sample_id", verify_integrity=True)


def _contrast(delta):
    values = np.asarray(delta, dtype=float)
    require(np.isfinite(values).all(), "Invalid contrast")
    result = dict(n=len(values), positive=int((values > 0).sum()), negative=int((values < 0).sum()),
                  ties=int((values == 0).sum()), q1=None, median=None, q3=None)
    if len(values):
        result.update(zip(("q1", "median", "q3"), map(float, np.quantile(values, [.25, .5, .75]))))
    return result


def _removal_bounds(summary):
    """Bounds over any 0, 1 or 2 discarded records, retaining exact ties in the denominator."""
    n, pos = summary["n"], summary["positive"]
    require(n > 0 and 0 <= pos <= n, "Invalid sign counts")
    low = min(MAX_EXCESS, pos, n - 1)
    high = min(MAX_EXCESS, n - pos, n - 1)
    return dict(max_removed=MAX_EXCESS, observed=pos / n,
                minimum=(pos - low) / (n - low), maximum=pos / (n - high))


def _summary(pairs):
    s = pairs.stroma_detected.gt(0)
    t = pairs.tumor_detected.gt(0)
    detection = dict(both=int((s & t).sum()), stroma_only=int((s & ~t).sum()),
                     tumor_only=int((t & ~s).sum()), neither=int((~s & ~t).sum()))
    contrasts = {}
    for field in ("signal", "detected", "rate", "log_depth"):
        contrasts[field] = dict(stroma_median=float(pairs["stroma_" + field].median()),
                                tumor_median=float(pairs["tumor_" + field].median()),
                                **_contrast(pairs["delta_" + field]))
    contrasts["adjusted"] = dict(stroma_median=None, tumor_median=None,
                                 **_contrast(pairs.adjusted.dropna()))
    return dict(assay_status="detected" if (s | t).any() else "no_detected_transcripts",
                specimen_detection=detection, contrasts=contrasts,
                adjusted_failures=int(pairs.adjusted.isna().sum()),
                deletion_bounds=_removal_bounds(contrasts["signal"]))


def _verify_previous(flow, previous):
    original = previous.set_index(["sample_id", "section_id"], verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(flow.sort_index(), original[flow.columns], check_dtype=False)
    return original[original.eligible].reset_index().set_index("sample_id", verify_integrity=True)


def _verify_deltas(pairs, previous, gene, summary, frozen):
    require(set(previous.index) == set(pairs.index), "Eligible specimen identifiers differ")
    previous = previous.loc[pairs.index]
    for prefix in ("stroma_", "tumor_", "delta_"):
        np.testing.assert_allclose(pairs[prefix + "signal"], previous[prefix + gene], atol=1e-10, rtol=0)
        np.testing.assert_allclose(pairs[prefix + "log_depth"], previous[prefix + "log_depth"],
                                   atol=1e-10, rtol=0)
    for name, field in ((gene, "signal"), ("log_depth", "log_depth")):
        for key, expected in frozen["metrics"][name].items():
            np.testing.assert_allclose(summary["contrasts"][field][key], expected, atol=1e-12, rtol=0)


def analyze():
    validate(FILES)
    raw = pd.read_csv(INPUT / FILES[0], sep="\t", dtype={k: str for k in IDS})
    genes = pd.read_csv(INPUT / FILES[1], sep="\t", keep_default_na=False)
    refs = pd.read_csv(INPUT / FILES[2], sep="\t", dtype={"sample_id": str}, index_col="section_id")
    previous = pd.read_csv(INPUT / FILES[3], sep="\t", dtype={"sample_id": str})
    frozen = json.loads((EVIDENCE / "spatial.json").read_text(encoding="utf8"))
    depth = _check_targets(raw, genes)
    scores, _ = panels()
    require(all(set(TARGETS).isdisjoint(w.index) for w in scores.values()), "Target leakage")
    data, audit = measure(raw, genes, refs)
    require(audit == frozen["audit"], "Pathology, source or count audit changed")
    pd.testing.assert_frame_equal(data[IDS], raw.loc[data.index, IDS])
    np.testing.assert_array_equal(data.depth, depth.loc[data.index])
    eligible, flow = _regions(data)
    baseline = _verify_previous(flow, previous)
    require(len(baseline) == frozen["eligible"] and not frozen["verified_patient_key"],
            "Review specimen independence or eligibility")
    result = dict(source="10.5281/zenodo.14204217", unit="specimen", verified_patient_key=False,
                  direction="stroma_minus_tumor", eligible=len(baseline), audit=audit,
                  eligible_spots=len(eligible), exclusions=frozen["exclusions"],
                  reuses_phase3b=True, inference="descriptive_only", targets={})
    for gene, stable_id in TARGETS.items():
        count = gene + "_counts"
        np.testing.assert_array_equal(data[count], raw.loc[data.index, gene])
        pairs = _pairs(eligible, gene)
        summary = _summary(pairs)
        _verify_deltas(pairs, baseline, gene, summary, frozen)
        support = dict(all_measured=_support(raw, gene), annotated_qc=_support(data, count),
                       stroma=_support(eligible[eligible.stroma], count),
                       tumor=_support(eligible[~eligible.stroma], count))
        result["targets"][gene] = dict(hgnc_id=stable_id, support=support, **summary)
    return result


def main():
    result = analyze()
    rows = [dict(target=gene, metric=field, **stats)
            for gene, target in result["targets"].items()
            for field, stats in target["contrasts"].items()]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "spatial.tsv", sep="\t", index=False, lineterminator="\n",
                              float_format="%.12g")
    (OUT / "spatial.json").write_text(json.dumps(result, indent=2, allow_nan=False,
                                               sort_keys=True) + "\n", encoding="utf8")
    print(f"Verified direct target contrasts in {result['eligible']} Bordet specimens.")


if __name__ == "__main__":
    main()
