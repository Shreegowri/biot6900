"""Rank within-patient lineage detection contrasts in five discovery studies.

Run python -m phase4d.atlas from the capstone directory. No clinical, treatment,
held-out Wu or external assay data enter marker discovery. Existing atlas labels
and expression-based QC make these descriptive markers of broad compartments,
not independent lineage validation or calibrated estimates of cell fractions.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.sparse import csr_matrix

from audit.atlas import require
from phase2.qc import annotation
from phase2.select import FLAG_COLUMNS, ID_COLUMNS, OUT, align, iter_csr

DEST = Path("work/phase4d/atlas_markers.tsv")
STUDIES = {"bassez_2021", "gao_2021", "liu_2023", "pal_2021", "tietscher_2023"}
CLASSES = ("caf", "tnk", "b", "myeloid", "endo", "mural", "epithelial")
OTHER = len(CLASSES)
EXCLUDE = {"FAP", "LRRC15", "HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2"}


def lineage(label):
    """Myofibroblasts, cycling stroma and unselected CAFs enter background only."""
    group = annotation(label)
    if group == "Immune":
        if label.startswith(("B_", "Plasma_")):
            return "b"
        if label.startswith(("CD4_", "CD8_", "T_", "NK")):
            return "tnk"
        require(label.startswith(("Mac", "cDC")) or label in {"Mast", "mDC", "pDC"},
                "Unexpected immune subtype")
        return "myeloid"
    return {"CAF": "other", "Myofibroblast": "other", "Prolif Stromal": "other",
            "Endothelial": "endo", "Mural": "mural", "Epithelial": "epithelial"}[group]


def aggregate():
    q = pd.read_csv(OUT/"qc.tsv.gz", sep="\t", usecols=["atlas_id"]+ID_COLUMNS+FLAG_COLUMNS,
                    index_col="atlas_id", keep_default_na=False)
    with h5py.File(OUT/"discovery.h5ad", "r") as h:
        obs = read_elem(h["obs"])
        genes = read_elem(h["var"]).index
        qc = align(obs, q)
        require(len(qc) == 448116 and genes.is_unique and genes.notna().all() and
                set(qc.batch) == STUDIES | {"wang_2024"} and
                tuple(h["X"].attrs["shape"]) == (len(qc), len(genes)), "Unexpected input axes")
        ok = qc.qc_pass & qc.batch.isin(STUDIES)
        kept = qc.loc[ok].copy()
        require(len(kept) == 402445 and kept.selected_caf.sum() == 28452 and
                not kept.patient_id.eq("").any() and not kept.ambiguous_specimen.any(),
                "Unexpected QC population")
        people = kept[["patient_id", "batch"]].drop_duplicates().sort_values("patient_id")
        require(people.patient_id.is_unique and set(people.batch) == STUDIES, "Unscoped patient")
        ids = pd.Index(people.patient_id).get_indexer(kept.patient_id)
        labels = kept.author_cell_type.map({x: lineage(x) for x in kept.author_cell_type.unique()})
        labels.loc[kept.selected_caf] = "caf"
        nclass = OTHER + 1
        codes = pd.Index((*CLASSES, "other")).get_indexer(labels)
        require((ids >= 0).all() and (codes >= 0).all(), "Unassigned cell")
        groups = np.full(len(obs), -1, dtype=int)
        groups[ok.to_numpy()] = ids*nclass + codes
        size = len(people)*nclass
        n = np.bincount(groups[groups >= 0], minlength=size)
        counts = np.zeros((size, len(genes)), dtype=np.int32)
        for i, j, block in iter_csr(h["X"]):
            ix = np.flatnonzero(groups[i:j] >= 0)
            if not len(ix):
                continue
            require(block.has_canonical_format and (block.data > 0).all() and
                    np.issubdtype(block.dtype, np.integer), "Expected positive unique UMI entries")
            active, inv = np.unique(groups[i:j][ix], return_inverse=True)
            pool = csr_matrix((np.ones(len(ix), np.int32), (inv, ix)),
                              shape=(len(active), j-i))
            block.data.fill(1)
            counts[active] += (pool @ block).toarray().astype(np.int32, copy=False)
        require((counts <= n[:, None]).all() and (counts >= 0).all() and n.sum() == len(kept),
                "Detection denominator error")
    print(f"QC counts by class {dict(zip((*CLASSES, 'other'), n.reshape(-1, nclass).sum(0).tolist()))}",
          flush=True)
    return genes, people.batch.to_numpy(), n.reshape(-1, nclass), counts.reshape(len(people), nclass, -1)


def rank(genes, studies, n, counts):
    total = n.sum(1)
    detected = counts.sum(axis=1, dtype=np.int32)
    legal = ~genes.isin(EXCLUDE) & ~genes.str.startswith(("MT-", "RPL", "RPS", "MRPL", "MRPS"))
    frames = []
    for k, name in enumerate(CLASSES):
        target = n[:, k]
        rest = total - target
        use = (target >= 20) & (rest >= 50)
        batches = np.unique(studies[use])
        require(use.sum() >= 10 and len(batches) >= 3, f"Insufficient patients for {name}")
        inside = counts[use, k] / target[use, None]
        outside = (detected[use] - counts[use, k]) / rest[use, None]
        diff = inside - outside
        per_study = np.stack([np.median(diff[studies[use] == b], axis=0) for b in batches])
        frame = pd.DataFrame(dict(lineage=name, gene=genes, donors=int(use.sum()),
                                  studies=len(batches), target_cells=int(target[use].sum()),
                                  rest_cells=int(rest[use].sum()), median_target=np.median(inside, axis=0),
                                  median_rest=np.median(outside, axis=0), median_delta=np.median(diff, axis=0),
                                  positive_donors=(diff > 0).sum(0), positive_fraction=(diff > 0).mean(0),
                                  positive_studies=(per_study > 0).sum(0)))
        frames.append(frame)
    # Each class has its own qualifying patients. The secondary check against
    # other class medians limits ubiquitous markers and prevents gene reuse.
    profile = np.stack([d.median_target.to_numpy() for d in frames])
    results = []
    for k, frame in enumerate(frames):
        frame["max_other_median"] = np.delete(profile, k, axis=0).max(0)
        keep = (legal & (frame.median_target >= 0.10) & (frame.median_delta >= 0.05) &
                (frame.positive_fraction >= 0.70) & (frame.positive_studies >= 3) &
                (frame.median_target > frame.max_other_median))
        result = frame.loc[keep].sort_values(["median_delta", "positive_fraction", "gene"],
                                             ascending=[False, False, True]).head(15).copy()
        print(CLASSES[k], int(keep.sum()), result.gene.tolist(), flush=True)
        require(len(result) >= 6, f"Too few markers for {CLASSES[k]}")
        result.insert(2, "rank", np.arange(1, len(result)+1))
        results.append(result)
    out = pd.concat(results, ignore_index=True)
    require(out.gene.is_unique and not set(out.gene) & EXCLUDE, "Duplicate or excluded marker")
    return out


def main():
    result = rank(*aggregate())
    DEST.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(DEST, sep="\t", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    main()
