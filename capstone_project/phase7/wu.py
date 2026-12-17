"""Exploratory Wu measurement audit. Run python -m phase7.wu after transfer.

One observation is one of the 19 previously eligible untreated tumors. Wu
has already been examined in prior phases. No outcomes enter this module.
Identity scores should separate the labeled lineage from competing cells.
A bulk signal could also follow the fraction of that lineage recovered by
the assay. For programs, partial rank agreement controls that fraction as a
sensitivity check. Capture biases, subtype mixtures and RNA-derived labels
preclude identifying pure activity, lineage proportions or causal effects.

Wu's major T-cells category includes NK/NKT cells. The B lineage includes
plasmablasts. PVL approximates mural cells. Both cancer and normal epithelial
cells enter the pooled epithelial lineage. Wu's CAF labels include myCAF-like
states, unlike the narrower discovery filter. These groupings are approximate.
"""
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from audit.atlas import require
from phase3 import base, paired
from phase4e.wu import assays


OUT = Path("work/phase7")
LINEAGES = ("caf", "tnk", "b", "myeloid", "endo", "mural", "epithelial")
GROUPS = {"CAFs": "caf", "T-cells": "tnk", "B-cells": "b", "Plasmablasts": "b",
          "Myeloid": "myeloid", "Endothelial": "endo", "PVL": "mural",
          "Normal Epithelial": "epithelial", "Cancer Epithelial": "epithelial"}
COUNTS = dict(b=4925, caf=5117, endo=6646, epithelial=20750,
              mural=4527, myeloid=5222, tnk=22747)
MIN_PAIRS = 8
MIN_CELLS = 20
SPLITS = 50


def lineage(panel):
    match = re.fullmatch(r"(?:id_([a-z]+)|nmf_([a-z]+)_\d+)", panel)
    require(match is not None and (match[1] or match[2]) in LINEAGES, "Unknown panel: " + panel)
    return match[1] or match[2]


def membership(source):
    """Do not select, re-rank or substitute genes using Wu expression."""
    source = source.loc[~source.panel.str.fullmatch(r"nmf_global_\d+")].copy()
    require(not source[["panel", "gene", "rank"]].isna().any().any()
            and not source.duplicated(["panel", "gene"]).any()
            and not source.duplicated(["panel", "rank"]).any()
            and source["rank"].gt(0).all() and not set(source.gene).intersection(base.TARGETS)
            and source.gene.str.fullmatch(r"\S+").all(), "Invalid frozen panel membership")
    panels = {k: a.gene.tolist() for k, a in source.sort_values(["panel", "rank"]).groupby("panel")}
    for key in panels:
        lineage(key)
    require(bool(panels), "No eligible lineage or local program panels")
    return panels


def read_wu(panels):
    weights, original = base.panels()
    genes = sorted({g for v in panels.values() for g in v})
    axis = sorted(set(genes) | set(original))
    for assay in ("sc", "bulk"):
        base.mapped(assay, axis)
    # Singleton columns preserve log1p(10,000 * counts / target-free depth)
    # for scoring the frozen panels and the separate synthetic mixtures.
    keys = ["gene_"+str(i) for i in range(len(genes))]
    weights.update({k: pd.Series(1., index=[g]) for k, g in zip(keys, genes, strict=True)})
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "DataFrame is highly fragmented", pd.errors.PerformanceWarning)
        samples, cells, bulk = assays(weights, axis)
    roster = paired.assemble(samples, cells, bulk).set_index("sample_id", verify_integrity=True)
    require(len(roster) == 19 and roster.case_id.is_unique and len(cells) == 100064,
            "Wrong paired assay roster")
    cells = cells.loc[cells.sample_id.isin(roster.index)].reset_index(drop=True)
    cells["lineage"] = cells.celltype_major.map(GROUPS)
    require(len(cells) == 69934 and cells.lineage.value_counts().to_dict() == COUNTS
            and set(cells.loc[cells.celltype_minor.isin(["NK cells", "NKT cells"]), "lineage"]) == {"tnk"}
            and set(cells.loc[cells.celltype_minor.eq("Plasmablasts"), "lineage"]) == {"b"},
            "Changed Wu cell annotation or denominator")
    bulk = bulk.set_index("sample_id", verify_integrity=True).loc[roster.index]
    x = cells[keys].to_numpy(float)
    b = bulk[keys].to_numpy(float)
    require(np.isfinite(x).all() and np.isfinite(b).all() and (x >= 0).all() and (b >= 0).all(),
            "Invalid normalized expression")
    return cells.drop(columns=keys), bulk.index, pd.Index(genes), x, b


def rho(a, b, *controls):
    """Rank within each analysis, then project both variables off control ranks."""
    ranks = rankdata(np.column_stack((a, b, *controls)), axis=0)
    ranks -= ranks.mean(axis=0)
    v, z = ranks[:, :2], ranks[:, 2:]
    if z.shape[1]:
        if np.linalg.matrix_rank(z) < z.shape[1]:
            return np.nan
        v = v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
    left, right = v.T
    size = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.clip(left @ right / size, -1, 1)) if size > 1e-10 else np.nan


def associations(bulk, within, fraction, depth):
    """LOO ranges quantify sensitivity to one tumor. They are not confidence intervals."""
    out = dict(bulk_fraction=rho(bulk, fraction), bulk_within=rho(bulk, within),
               within_fraction=rho(within, fraction), partial=rho(bulk, within, fraction),
               within_depth=rho(within, depth), partial_depth=rho(bulk, within, fraction, depth))
    for key, args in [("partial", (bulk, within, fraction)), ("fraction", (bulk, fraction))]:
        values = [rho(*(np.delete(x, i) for x in args)) for i in range(len(bulk))]
        out[key+"_loo_min"] = float(np.min(values))
        out[key+"_loo_max"] = float(np.max(values))
    return out


def split_reliability(scores, groups, seed):
    """Median Spearman across 50 random disjoint within-tumor half splits.

    The two halves share tissue handling and tumor biology. This is a sampling
    consistency check only. Each random split uses the same donors and cells
    across all scores for a given lineage, without treating splits as replicates.
    """
    rng = np.random.default_rng(seed)
    halves = np.empty((SPLITS, 2, len(groups)))
    for i, indices in enumerate(groups):
        width = len(indices) // 2
        if not width:
            return np.nan
        rows = rng.permuted(np.tile(indices, (SPLITS, 1)), axis=1)[:, :2*width]
        halves[:, :, i] = scores[rows].reshape(SPLITS, 2, width).mean(axis=2)
    ranks = rankdata(halves, axis=2)
    ranks -= ranks.mean(axis=2, keepdims=True)
    values = paired.correlate(ranks[:, 0], ranks[:, 1])
    return float(np.median(values))


def mixture(target, background):
    """Synthetic equal-RNA mixtures in counts per 10,000, before log transform.

    Change the target RNA fraction from 5% to 25% with expression fixed.
    Separately double panel transcripts in target cells, renormalize to a
    fixed total and hold the RNA fraction at 10%. This is a constructed
    response of the score, never an observed biological or clinical effect.
    """
    require(np.isfinite(target).all() and np.isfinite(background).all()
            and (target >= 0).all() and (background >= 0).all()
            and max(target.sum(), background.sum()) <= 10000.0001, "Invalid mixture inputs")
    def score(fraction, expression):
        return np.log1p(fraction * expression + (1 - fraction) * background).mean()
    doubled = target * 2 / (1 + target.sum() / 10000)
    return score(.25, target) - score(.05, target), score(.1, doubled) - score(.1, target)


def groups_for(labels, samples, chosen, target, threshold):
    """Keep tumors with adequate representation on both sides of each comparison."""
    return [(j, a, b) for j, sample in enumerate(samples)
            if len(a := np.flatnonzero((chosen == sample) & (labels == target))) >= threshold
            and len(b := np.flatnonzero((chosen == sample) & (labels != target))) >= MIN_CELLS]


def measure(name, selected, identities, data, groups, *, primary=False):
    cells, samples, genes, x, b = data
    target = lineage(name)
    cols = genes.get_indexer(selected)
    require((cols >= 0).all() and len(set(cols)) == len(selected) > 0, "Panel coverage changed")
    scores = x[:, cols].mean(axis=1)
    bulk = b[:, cols].mean(axis=1)
    depth = cells.depth.to_numpy(float)
    labels = cells.lineage.to_numpy()
    rows, matched, simulated = [], [], []
    for j, a, other in groups:
        rows.append((bulk[j], scores[a].mean(), len(a)/(len(a)+len(other)), depth[a].mean(),
                     scores[other].mean(), len(a), len(other)))
        if primary:
            for comparison in LINEAGES:
                if comparison == target:
                    continue
                c = other[labels[other] == comparison]
                if len(c) >= MIN_CELLS:
                    matched.append((comparison, scores[a].mean() - scores[c].mean()))
            mean = lambda ids: np.expm1(x[np.ix_(ids, cols)]).mean(axis=0)
            simulated.append(mixture(mean(a), mean(other)))
    overlap = sorted(set(selected) & identities) if name.startswith("nmf_") else []
    out = dict(panel=name, lineage=target, genes=len(selected), n=len(rows),
               shared_identity_genes=len(overlap), shared_symbols=",".join(overlap))
    require(len(rows) >= MIN_PAIRS, "Inadequate matched support for "+name)
    bulk, within, fraction, library, rest, n, n_rest = np.array(rows).T
    out.update(higher=int((within > rest).sum()), higher_fraction=float((within > rest).mean()),
               median_difference=np.median(within-rest), median_target_cells=np.median(n),
               min_target_cells=int(n.min()), min_background_cells=int(n_rest.min()),
               **associations(bulk, within, fraction, library),
               split_reliability=split_reliability(scores, [a for j, a, other in groups],
                                                   7210 + LINEAGES.index(target)))
    if not primary:
        return out
    contrasts = []
    for key in LINEAGES:
        if key == target:
            continue
        d = np.array([v for k, v in matched if k == key])
        contrasts.append(dict(panel=name, lineage=target, competitor=key, n=len(d),
                              higher=int((d > 0).sum()), adequate=len(d) >= MIN_PAIRS,
                              median_difference=np.median(d) if len(d) else np.nan))
    mix = dict(panel=name, lineage=target, n=len(rows), simulated=True,
               median_fraction_shift=np.median(simulated, axis=0)[0],
               median_transcript_shift=np.median(simulated, axis=0)[1])
    return out, contrasts, mix


def analyze(panels, data):
    cells, samples, *_ = data
    identities = set().union(*(set(panels.get("id_"+k, ())) for k in LINEAGES))
    results, variations, alternatives, artificial, support = [], [], [], [], []
    group = {}
    for key in LINEAGES:
        for minimum in (1, MIN_CELLS, 50):
            g = groups_for(cells.lineage.to_numpy(), samples, cells.sample_id.to_numpy(), key, minimum)
            group[key, minimum] = g
            support.append(dict(lineage=key, identity_in_transfer="id_"+key in panels,
                                min_target=minimum, min_background=MIN_CELLS,
                                pairs=len(g), all_cells=int((cells.lineage == key).sum()),
                                eligible_cells=sum(len(a) for _, a, _ in g)))
    for name, selected in panels.items():
        key = lineage(name)
        main, pairwise, simulation = measure(name, selected, identities, data,
                                             group[key, MIN_CELLS], primary=True)
        results.append(main)
        alternatives.extend(pairwise)
        artificial.append(simulation)
        for minimum in (1, 50):
            variations.append(dict(scenario="min"+str(minimum),
                                   **measure(name, selected, identities, data, group[key, minimum])))
        reduced = [v for v in selected if v not in identities]
        if name.startswith("nmf_") and len(reduced) >= 3:
            variations.append(dict(scenario="without_identity",
                                   **measure(name, reduced, identities, data, group[key, MIN_CELLS])))
    return dict(wu=results, wu_sensitivity=variations, wu_lineages=alternatives,
                wu_support=support, wu_simulated=artificial)


def main():
    panels = membership(pd.read_csv(OUT/"transfer.tsv", sep="\t", keep_default_na=False))
    print("Identities absent from transfer:", sorted(k for k in LINEAGES if "id_"+k not in panels))
    results = analyze(panels, read_wu(panels))
    for name, rows in results.items():
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT/(name+".tsv"), sep="\t", index=False, lineterminator="\n",
                     float_format="%.15g", na_rep="NA")
    columns = ["panel", "genes", "n", "higher", "bulk_fraction", "partial", "partial_loo_min",
               "partial_loo_max", "split_reliability", "shared_identity_genes"]
    print(pd.DataFrame(results["wu"])[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
