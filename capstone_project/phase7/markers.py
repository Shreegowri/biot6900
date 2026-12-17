"""Select markers in single cells and test them one study at a time.

Run python -m phase7.markers after Phase 2. I used detection within each
donor to ask how well a panel separates one group from its closest competitor
among well-sampled groups. I gave each study equal weight and used the
one-standard-error rule to favor a small panel. With so few studies, that
rule only guides panel size.

Each outer split repeats marker selection without the held-out study.
The original cell labels and quality checks are shared across splits.
This tests how well the markers transfer under those labels.
"""
import os
for lib in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "BLIS"):
    os.environ[lib + "_NUM_THREADS"] = "1"

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit.atlas import require
from phase4d.atlas import CLASSES, EXCLUDE, STUDIES, aggregate

DEST = Path("work/phase7")
RESERVED = EXCLUDE | set("ESR1 PGR ERBB2 AURKA BIRC5 CCNB1 MKI67 MYBL2 CD3D CD79A LST1 MS4A1 PTPRC TYROBP".split())
SIZES = (5, 10, 15, 20, 30, 50)
ALL = "all"


@dataclass
class Fit:
    order: list
    scores: np.ndarray
    target: np.ndarray
    support: np.ndarray
    positive: np.ndarray
    patients: np.ndarray
    studies: np.ndarray


class Discovery:
    """Arrays use the existing study-scoped patient groups as rows."""

    def __init__(self, genes, studies, n, counts):
        self.genes, self.study, self.n = pd.Index(genes), np.asarray(studies), n
        self.total = n.sum(axis=1)
        self.detected = counts.sum(axis=1, dtype=np.int32)
        self.counts = counts
        require(self.genes.is_unique and not self.genes.hasnans and
                n.shape == (len(studies), len(CLASSES)+1) and
                counts.shape == (*n.shape, len(genes)) and
                (n >= 0).all() and (counts >= 0).all() and
                (counts <= n[:, :, None]).all(), "Detection axes or counts changed")
        self.usable = (n[:, :-1] >= 20) & ((self.total[:, None] - n[:, :-1]) >= 50)
        self.legal = (~self.genes.isin(RESERVED) &
                      ~self.genes.str.startswith(("MT-", "RPL", "RPS", "MRPL", "MRPS")))

    def fit(self, omit):
        train = ~np.isin(self.study, list(omit))
        shape = (len(CLASSES), len(self.genes))
        profile, score, support, positive = [np.empty(shape) for _ in range(4)]
        patients, studies = [], []
        for k in range(len(CLASSES)):
            use = train & self.usable[:, k]
            labs = np.unique(self.study[use])
            patients.append(int(use.sum()))
            studies.append(len(labs))
            # All seven competitor profiles must be estimable for exclusivity.
            require(use.sum() >= 10 and len(labs) >= 2, "Insufficient support for marker ranking")
            just = self.counts[use, k]
            target = self.n[use, k]
            inside = just / target[:, None]
            outside = (self.detected[use] - just) / (self.total[use] - target)[:, None]
            diff = inside - outside
            profile[k] = np.median(inside, axis=0)
            score[k] = np.median(diff, axis=0)
            support[k] = (diff > 0).mean(axis=0)
            positive[k] = sum(np.median(diff[self.study[use] == s], axis=0) > 0 for s in labs)
        orders = []
        for k in range(len(CLASSES)):
            other = np.delete(profile, k, axis=0).max(axis=0)
            # Two inner training studies can remain for a lineage. Then require
            # a positive median in both. Otherwise use the original three-study rule.
            keep = (self.legal & (profile[k] >= .10) & (score[k] >= .05) &
                    (support[k] >= .70) & (positive[k] >= min(3, studies[k])) &
                    (profile[k] > other))
            ok = np.flatnonzero(keep)
            order = np.lexsort((self.genes.to_numpy()[ok], -support[k, ok], -score[k, ok]))
            orders.append(ok[order])
        selected = np.concatenate(orders)
        require(len(np.unique(selected)) == len(selected), "Overlapping lineage markers")
        return Fit(orders, score, profile, support, positive, np.array(patients), np.array(studies))

    def measure(self, k, lab, panel):
        """One paired gap per donor. Never combine cells across study boundaries."""
        use = (self.study == lab) & self.usable[:, k]
        sizes = self.n[use, :-1]
        numer = self.counts[use, :-1][:, :, panel].mean(axis=2)
        rates = np.divide(numer, sizes, out=np.full_like(numer, np.nan), where=sizes >= 20)
        focal = rates[:, k].copy()
        pooled = ((self.detected[use][:, panel].mean(axis=1) - numer[:, k]) /
                  (self.total[use] - sizes[:, k]))
        rates[:, k] = np.nan
        observed = np.isfinite(rates).any(axis=1)
        delta = focal[observed] - np.nanmax(rates[observed], axis=1)
        return delta, focal - pooled, focal[:, None] - rates


def choose(sizes, gaps):
    """Rows are panel sizes. Columns are held-out studies with usable targets."""
    require(len(sizes) == gaps.shape[0] and gaps.shape[1] >= 2 and np.isfinite(gaps).all()
            and np.all(np.diff(sizes) > 0), "Invalid size comparison")
    mean = gaps.mean(axis=1)
    se = gaps.std(axis=1, ddof=1) / np.sqrt(gaps.shape[1])
    best = int(np.argmax(mean))
    ix = np.flatnonzero(mean >= mean[best]-se[best])[0]
    return int(sizes[ix]), mean, se


def select(data, fits, outer, k, records):
    train = frozenset() if outer == ALL else frozenset([outer])
    ref = fits[train]
    panel = "id_"+CLASSES[k]
    evidence = {}
    for lab in sorted(set(data.study) - train):
        qualifying = (data.study == lab) & data.usable[:, k]
        if qualifying.any() and ((data.n[qualifying, :-1] >= 20).sum(axis=1) >= 2).any():
            evidence[lab] = fits[train | {lab}].order[k]
    if len(evidence) < 2:
        return np.array([], dtype=int), "insufficient_validation_studies"
    limit = min([len(ref.order[k])] + [len(idx) for idx in evidence.values()])
    if limit < 2:
        return np.array([], dtype=int), "insufficient_shared_size"
    sizes = [m for m in SIZES if m <= limit] or [limit]
    gaps = np.array([[np.median(data.measure(k, s, v[:m])[0]) for s, v in evidence.items()]
                     for m in sizes])
    size, mean, se = choose(sizes, gaps)
    for i, m in enumerate(sizes):
        records.append(dict(panel=panel, outer=outer, size=m, inner_studies=len(evidence),
                            min_available=limit, mean_gap=mean[i], se_gap=se[i],
                            chosen=(size == m and mean.max() > 0)))
    if mean.max() <= 0:
        return np.array([], dtype=int), "no_positive_inner_gap"
    return ref.order[k][:size], "selected"


def positive_rate(values):
    return float((values > 0).mean()) if len(values) else np.nan


def evaluate(data):
    labs = sorted(set(data.study))
    fits = {frozenset(x): data.fit(x) for i in (0, 1, 2) for x in combinations(labs, i)}
    final = fits[frozenset()]
    ids, tuning, holdout, rivals, candidates, recurrence, folds = [], [], [], [], [], [], []
    for k, lineage in enumerate(CLASSES):
        panel = "id_" + lineage
        selected, status = select(data, fits, ALL, k, tuning)
        print(panel, status, len(selected), data.genes[selected].tolist(), flush=True)
        for rank, idx in enumerate(selected, 1):
            ids.append(dict(panel=panel, gene=data.genes[idx], rank=rank))
        for rank, idx in enumerate(final.order[k][:max(SIZES)], 1):
            candidates.append(dict(panel=panel, gene=data.genes[idx], rank=rank,
                                   donors=final.patients[k], studies=final.studies[k],
                                   eligible_genes=len(final.order[k]), selected_size=len(selected),
                                   status=status, median_target=final.target[k, idx],
                                   median_delta=final.scores[k, idx],
                                   donor_support=final.support[k, idx],
                                   positive_studies=int(final.positive[k, idx])))
        used = []
        for lab in labs:
            f = fits[frozenset([lab])]
            reduced, reason = select(data, fits, lab, k, tuning)
            folds.extend(dict(panel=panel, held_out=lab, gene=data.genes[g], rank=i)
                         for i, g in enumerate(reduced, 1))
            used.append(set(reduced))
            common = len(set(reduced) & set(selected))
            union = len(set(reduced) | set(selected))
            row = dict(panel=panel, held_out=lab, training_donors=f.patients[k],
                       training_studies=f.studies[k], status=reason, size=len(reduced),
                       final_size=len(selected), shared=common, jaccard=common/union if union else np.nan,
                       eligible_donors=int(((data.study == lab) & data.usable[:, k]).sum()),
                       compared_donors=0, median_gap=np.nan, positive_fraction=np.nan,
                       median_vs_rest=np.nan)
            if len(reduced):
                gap, rest, others = data.measure(k, lab, reduced)
                if len(rest):
                    row["median_vs_rest"] = np.median(rest)
                if len(gap):
                    row.update(compared_donors=len(gap), median_gap=np.median(gap),
                               positive_fraction=positive_rate(gap))
                else:
                    row["status"] = "no_evaluable_held_out_donors"
                for j, name in enumerate(CLASSES):
                    if j != k:
                        v = others[:, j]
                        v = v[np.isfinite(v)]
                        rivals.append(dict(panel=panel, held_out=lab, competitor=name, donors=len(v),
                                           median_gap=np.median(v) if len(v) else np.nan,
                                           positive_fraction=positive_rate(v)))
            holdout.append(row)
        for i in selected:
            recurrence.append(dict(panel=panel, gene=data.genes[i], omissions=len(labs),
                                   reselections=sum(i in s for s in used)))
    cols = ["panel", "gene", "rank"]
    identity = pd.DataFrame(ids, columns=cols)
    require(identity.gene.is_unique and not set(identity.gene) & RESERVED, "Marker overlap")
    scores = pd.DataFrame(final.scores.T, index=data.genes, columns=CLASSES)
    scores["detection"] = data.detected.sum(axis=0) / data.total.sum()
    return dict(identity=identity, identity_scores=scores.rename_axis("gene").reset_index(),
                identity_tuning=pd.DataFrame(tuning), identity_holdout=pd.DataFrame(holdout),
                identity_folds=pd.DataFrame(folds),
                identity_competitors=pd.DataFrame(rivals), identity_candidates=pd.DataFrame(candidates),
                identity_recurrence=pd.DataFrame(recurrence))


def main():
    with threadpool_limits(limits=1):
        data = Discovery(*aggregate())
        require(set(data.study) == STUDIES and len(data.study) == 81, "Changed study roster")
        tables = evaluate(data)
    DEST.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(DEST/(name+".tsv"), sep="\t", index=False,
                     float_format="%.15g", lineterminator="\n")


if __name__ == "__main__":
    main()
