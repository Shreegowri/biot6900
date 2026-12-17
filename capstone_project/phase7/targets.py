"""Localize individual transcripts in Wu without outcomes or trial records.

Run python -m phase7.targets after the Wu input audit and Phase 3.
Output is aggregate only. Detection means at least one deposited count,
with a separate two-count sensitivity. All summaries are across tumors.
"""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from phase3 import base
from phase7.common import OUT, PUBLIC, load, write, require
from phase7.wu import read_wu, LINEAGES, MIN_CELLS


PANELS = {
    "id_b": ["MZB1", "JCHAIN", "CD79B", "POU2AF1"],
    "id_myeloid": ["FCER1G", "AIF1", "LYZ", "HLA-DRA", "HLA-DPA1"],
}


def selected():
    lock = json.loads((PUBLIC/"lock.json").read_text(encoding="utf8"))
    text = (PUBLIC/"selected.tsv").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(text).hexdigest() == lock["selected"], "Changed Phase 7 selection")
    frame = load("selected", PUBLIC)
    targets = frame[frame.panel.isin(PANELS)].sort_values(["panel", "rank"])
    require(targets.gene.is_unique and targets.groupby("panel").gene.agg(list).to_dict() == PANELS,
            "Changed B or myeloid panel")
    return PANELS


def counts_from_log(x, depth):
    """Reverse Phase 3 normalization and stop unless all raw counts are recovered."""
    y = np.expm1(x) * depth[:, None] / 10000.
    require(np.isfinite(y).all() and (y >= 0).all() and np.allclose(y, np.rint(y), atol=1e-7, rtol=0),
            "Failed to recover deposited integer counts")
    return np.rint(y).astype(np.int64)


def summarize(cells, samples, genes, counts, panels):
    """Give each matched tumor one vote across its expressed cells."""
    require(len(samples) == len(set(samples)) and set(samples) == set(cells.sample_id)
            and genes.is_unique and set(genes) == {g for v in panels.values() for g in v}
            and counts.shape == (len(cells), len(genes)) and cells.cell_id.is_unique
            and np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all(),
            "Cell, gene or sample mismatch")
    major = cells.celltype_major.to_numpy()
    labels = cells.lineage.to_numpy()
    sample = cells.sample_id.to_numpy()
    groups = {k: np.flatnonzero(sample == k) for k in samples}
    primary, comparisons = [], []
    for panel, symbols in panels.items():
        lineage = panel.split("_", 1)[1]
        others = {k: labels == k for k in LINEAGES if k != lineage}
        for symbol in symbols:
            for cut in (1, 2):
                hits = counts[:, genes.get_loc(symbol)] >= cut
                pairs, shares, contrasts = [], [], {}
                for rows in groups.values():
                    target = rows[labels[rows] == lineage]
                    rest = rows[labels[rows] != lineage]
                    if min(len(target), len(rest)) < MIN_CELLS:
                        continue
                    pos = hits[target].sum()
                    detected = hits[rows].sum()
                    pairs.append((pos/len(target), hits[rest].mean()))
                    if detected:
                        shares.append(pos/detected)
                    # Each pair below uses a matched tumor with >=20 cells on
                    # each side. Plasmablasts are already part of pooled B.
                    for name, mask in others.items():
                        competitor = rows[mask[rows]]
                        if len(competitor) >= MIN_CELLS:
                            contrasts.setdefault((lineage, name), []).append(
                                (pos/len(target), hits[competitor].mean()))
                    if lineage == "b":
                        b = rows[major[rows] == "B-cells"]
                        plasma = rows[major[rows] == "Plasmablasts"]
                        if min(len(b), len(plasma)) >= MIN_CELLS:
                            contrasts.setdefault(("B-cells", "Plasmablasts"), []).append(
                                (hits[b].mean(), hits[plasma].mean()))
                require(len(pairs) > 0, "No matched target lineage")
                t, o = np.asarray(pairs).T
                info = dict(panel=panel, gene=symbol, min_counts=cut)
                primary.append(dict(**info, tumors=len(t), coverage=np.median(t),
                                    coverage_q25=np.quantile(t, .25), coverage_q75=np.quantile(t, .75),
                                    background=np.median(o), median_paired_gap=np.median(t-o),
                                    higher=int((t > o).sum()), tumors_positive=len(shares),
                                    lineage_share=np.median(shares) if shares else np.nan))
                for (first, second), data in contrasts.items():
                    a, b = np.asarray(data).T
                    comparisons.append(dict(**info, first=first, second=second, tumors=len(a),
                                            first_detection=np.median(a), second_detection=np.median(b),
                                            median_paired_gap=np.median(a-b),
                                            higher=int((a > b).sum()), ties=int((a == b).sum())))
    return pd.DataFrame(primary), pd.DataFrame(comparisons)


def main():
    panels = selected()
    requested = [g for v in panels.values() for g in v]
    require(base.mapped("sc", requested) == requested, "Expected direct Wu source symbols")
    cells, samples, genes, x, _ = read_wu(panels)
    counts = counts_from_log(x, cells.depth.to_numpy())
    summary, contrasts = summarize(cells, samples, genes, counts, panels)
    require(len(summary) == 18 and len(contrasts) == 116
            and summary.tumors.eq(summary.panel.map({"id_b": 17, "id_myeloid": 19})).all()
            and summary.tumors_positive.gt(0).all(), "Changed tumor or comparison roster")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("targets", summary), ("targets_lineages", contrasts)):
        write(table, name)
        released = PUBLIC/(name+".tsv")
        if released.exists():
            require(released.read_text(encoding="utf8") == (OUT/released.name).read_text(encoding="utf8"),
                    "Regenerated results differ from " + str(released))
    print(summary[summary.min_counts == 1].round(4).to_string(index=False))
    subset = contrasts[(contrasts.min_counts == 1) & (contrasts["first"] == "B-cells")]
    print(subset.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
