"""Held-out Wu matched assay diagnostics. Exploratory tumor-level estimates only."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from audit.atlas import require
from phase3 import base, paired

OUT = Path("work/phase4e")


def programs():
    source = pd.read_csv(OUT/"programs.tsv", sep="\t").sort_values(["factor", "rank"])
    require(source.gene.is_unique and not set(source.gene).intersection(base.TARGETS)
            and source.factor.tolist() == np.repeat([1, 2, 3, 4], 10).tolist()
            and source["rank"].tolist() == list(range(1, 11))*4,
            "Expected four disjoint ranked programs")
    weights, original = base.panels()
    for i, block in source.groupby("factor"):
        genes = block.gene.tolist()
        if i == 2:
            require("HSPA1B" in genes, "Changed trial coverage")
            # Wu has all ten genes. Only nine have unambiguous I-SPY2 coverage.
            weights["F2_full"] = pd.Series(1/10, index=genes)
            genes = [g for g in genes if g != "HSPA1B"]
        weights[f"F{i}"] = pd.Series(1/len(genes), index=genes)
    genes = sorted(set(original) | set(source.gene))
    for assay in ("sc", "bulk"):
        base.mapped(assay, genes)
    return weights, genes


def assays(weights, genes):
    base.verify(["wu"], online=False)
    samples = base.metadata("samples")
    require(samples.sample_id.equals(base.load("samples").sample_id), "Wrong sample roster")
    raw = base.wu.read_bulk(base.wu.RAW)
    require(raw.index.equals(pd.Index(base.table("wu/bulk_genes.tsv.gz").symbol))
            and raw.columns.equals(pd.Index(samples[samples.bulk_matched]
                                             .sort_values("bulk_column").sample_id)),
            "Unexpected bulk axes")
    counts = raw.loc[base.mapped("bulk", genes)].T
    counts.columns = genes
    bulk = base.compute(counts, raw.sum(axis=0).to_numpy(), weights).rename_axis("sample_id").reset_index()
    cells = base.extract_sparse("sc", base.metadata("cells", True), base.table("wu/genes.tsv"),
                                weights, genes)
    cells["is_caf"] = cells.celltype_major.eq("CAFs")
    for name, frame, key in [("bulk", bulk, "sample_id"), ("cells", cells, "cell_id")]:
        previous = base.load(name)
        require(previous[key].equals(frame[key]), "Changed Phase 3 record order")
        for col in ("depth", "marker_score", "nmf_score", "pan_score"):
            np.testing.assert_allclose(previous[col], frame[col], rtol=0, atol=1e-12)
    return samples, cells, bulk


def correlations(x):
    """Re-rank within each tumor omission before partialling out captured CAF fraction."""
    a, b, z = rankdata(x, axis=1).transpose(2, 0, 1)
    a, b, z = [v-v.mean(1, keepdims=True) for v in (a, b, z)]
    return dict(bulk_caf=paired.correlate(a, b), bulk_abundance=paired.correlate(a, z),
                caf_abundance=paired.correlate(b, z), partial_bulk_caf=paired.partial(a, b, z))


def summarize(df):
    for minimum, n in paired.EXPECTED.items():
        data = df.loc[df.n_caf >= minimum, ["bulk", "caf", "caf_fraction"]].to_numpy()
        require(data.shape == (n, 3) and np.isfinite(data).all(), "Changed paired cohort")
        point = correlations(data[None, ...])
        omissions = correlations(data[np.where(~np.eye(n, dtype=bool))[1].reshape(n, n-1)])
        require(np.isfinite(list(omissions.values())).all(), "Constant rank after tumor omission")
        influence = omissions["partial_bulk_caf"]
        yield dict(min_cafs=minimum, n=n, **{k: v[0] for k, v in point.items()},
                   partial_loo_min=influence.min(), partial_loo_max=influence.max(),
                   partial_loo_sign_changes=int((influence*point["partial_bulk_caf"][0] < 0).sum()))


def lineages(cells, name):
    """Matched within-tumor CAF vs each author lineage with at least 20 cells on each side."""
    groups = (cells.assign(any_detected=cells[name].gt(0))
              .groupby(["sample_id", "celltype_major"], observed=True)
              .agg(size=(name, "size"), score=(name, "mean"), detected=("any_detected", "mean")))
    groups = groups[groups["size"] >= 20]
    caf = groups.xs("CAFs", level=1)
    for lineage in sorted(set(groups.index.get_level_values(1)) - {"CAFs"}):
        comp = groups.xs(lineage, level=1)
        common = caf.index.intersection(comp.index)
        a, b = caf.loc[common], comp.loc[common]
        yield dict(lineage=lineage, pairs=len(a), median_caf=a.score.median(),
                   median_other=b.score.median(), median_difference=(a.score-b.score).median(),
                   higher_in_caf=int((a.score > b.score).sum()),
                   caf_any_detection=a.detected.median(), other_any_detection=b.detected.median())


def main():
    weights, genes = programs()
    samples, cells, bulk = assays(weights, genes)
    roster = paired.assemble(samples, cells, bulk).set_index("sample_id")
    cells = cells[cells.sample_id.isin(roster.index)]
    bulk = bulk.set_index("sample_id").loc[roster.index]
    scores, contrasts = [], []
    for name in ["F1", "F2", "F3", "F4", "F2_full", "marker_score", "nmf_score"]:
        info = dict(program=name, genes=len(weights[name]))
        caf = cells[cells.is_caf].groupby("sample_id")[name].mean()
        frame = roster.assign(bulk=bulk[name], caf=caf)
        scores.extend({**info, **row} for row in summarize(frame))
        contrasts.extend({**info, **row} for row in lineages(cells, name))
    results = pd.DataFrame(scores)
    for suffix, frame in [("", results), ("_lineages", pd.DataFrame(contrasts))]:
        frame.to_csv(OUT/f"wu{suffix}.tsv", index=False, sep="\t", float_format="%.15g",
                     lineterminator="\n")
    print(results[results.min_cafs.eq(1)].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
