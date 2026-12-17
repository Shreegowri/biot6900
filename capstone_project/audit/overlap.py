"""Audit possible shared libraries without linking patients on 10x barcodes."""
from itertools import combinations
import re

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .atlas import RAW, OUT, require

BARCODE = re.compile("[ACGT]{16}")
BASSEZ = "bassez_2021"
QIAN = "qian_2020"
MIN_MATCH = 100
MIN_FRACTION = 0.5
SAMPLE = 64


def unique_barcodes(index, rows):
    """Retain only unambiguous tags within this particular source label."""
    lookup = {}
    for row in rows:
        tags = BARCODE.findall(index[row])
        require(len(tags) == 1, "Ambiguous 16-base tag")
        tag = tags[0]
        lookup[tag] = row if tag not in lookup else None
    return {tag: row for tag, row in lookup.items() if row is not None}


def similarities(a, b):
    """Medians of detection-set Jaccard and count-weighted Jaccard."""
    require(a.shape == b.shape and a.shape[0] > 0, "Unpaired control data")
    common = a.minimum(b)
    union = a.maximum(b)
    detection = common.getnnz(axis=1) / union.getnnz(axis=1)
    counts = common.sum(axis=1).A1 / union.sum(axis=1).A1
    return float(np.median(detection)), float(np.median(counts))


def read_rows(matrix, ptr, rows):
    """Select a few CSR rows without materializing the expression matrix."""
    indices, values = matrix["indices"], matrix["data"]
    slices = [slice(ptr[i], ptr[i + 1]) for i in rows]
    data = np.concatenate([values[s] for s in slices])
    cols = np.concatenate([indices[s] for s in slices])
    offsets = np.cumsum([0] + [s.stop - s.start for s in slices])
    result = csr_matrix((data, cols, offsets), shape=(len(rows), matrix.attrs["shape"][1]))
    result.eliminate_zeros()
    result.sort_indices()
    return result


def contrast(matrix, ptr, pairs):
    a, b = (read_rows(matrix, ptr, ids) for ids in zip(*pairs))
    genes, counts = similarities(a, b)
    shifted_genes, shifted_counts = similarities(a, b[np.roll(np.arange(b.shape[0]), 1)])
    return dict(compared=len(pairs), gene_jaccard=genes, umi_jaccard=counts,
                shifted_gene_jaccard=shifted_genes, shifted_umi_jaccard=shifted_counts)


def compare_libraries(specimens):
    with h5py.File(RAW / "global.h5ad", "r") as h5:
        obs = h5["obs"]
        index = obs["index"].asstr()[:]
        keys = pd.DataFrame({c: obs[c]["categories"].asstr()[:][obs[c]["codes"][:]]
                             for c in ["batch", "donor_id"]})
        groups = keys.groupby(["batch", "donor_id"], sort=True).indices
        require({k: len(v) for k, v in groups.items()} ==
                specimens.set_index(["batch", "donor_id"]).cells.to_dict(),
                "Atlas labels differ from specimens")
        lookup = {}
        for key, rows in groups.items():
            if key[0] == BASSEZ:
                require(all(index[i].startswith(f"bassez__{key[1]}_Pre_") for i in rows),
                        "Unexpected BIOKEY donor or time")
            lookup[key] = unique_barcodes(index, rows)
            require(lookup[key], "No unambiguous barcode in a source label")

        matrix = h5["raw/X"]
        ptr = matrix["indptr"][:]
        results, ordinary = [], []
        for left, right in combinations(sorted(lookup), 2):
            a, b = lookup[left], lookup[right]
            shared = a.keys() & b.keys()
            frac = len(shared) / min(len(a), len(b))
            high = len(shared) >= MIN_MATCH and frac >= MIN_FRACTION
            record = dict(batch_a=left[0], donor_a=left[1], batch_b=right[0], donor_b=right[1],
                          unique_a=len(a), unique_b=len(b), shared=len(shared),
                          fraction_smaller=frac, high_overlap=high)
            if high:
                tags = sorted(shared)
                pairs = [(a[tags[i]], b[tags[i]]) for i in np.linspace(0, len(tags)-1, SAMPLE, dtype=int)]
                record.update(contrast(matrix, ptr, pairs))
            elif left[0] == BASSEZ and right[0] == QIAN and shared:
                tag = min(shared)
                ordinary.append((a[tag], b[tag]))
            results.append(record)

        pairs = pd.DataFrame(results)
        flagged = pairs[pairs.high_overlap]
        require(set(flagged.batch_a) == {BASSEZ} and set(flagged.batch_b) == {QIAN}
                and len(flagged) == 13 and flagged.donor_a.is_unique and flagged.donor_b.is_unique,
                "Review unexpected high-overlap study pairs")
        require(len(ordinary) >= SAMPLE, "Insufficient same-tag controls")
        controls = contrast(matrix, ptr, [ordinary[i] for i in np.linspace(0, len(ordinary)-1, SAMPLE, dtype=int)])

    pairs.to_csv(OUT / "overlap.tsv", sep="\t", index=False, float_format="%.8f")
    stats = dict(combinations=len(pairs), across_studies=int((pairs.batch_a != pairs.batch_b).sum()),
                 omitted_ambiguous_rows=len(index) - sum(map(len, lookup.values())),
                 min_shared=MIN_MATCH, min_fraction_smaller=MIN_FRACTION,
                 high_overlap=len(flagged), shared_barcodes=int(flagged.shared.sum()),
                 max_remaining_fraction=float(pairs.loc[~pairs.high_overlap, "fraction_smaller"].max()),
                 same_tag_low_overlap_control=controls,
                 flagged_pair_median_ranges={col: [float(flagged[col].min()), float(flagged[col].max())]
                                             for col in ["gene_jaccard", "umi_jaccard", "shifted_gene_jaccard",
                                                         "shifted_umi_jaccard"]},
                 flagged_fraction_range=[float(flagged.fraction_smaller.min()),
                                         float(flagged.fraction_smaller.max())])
    return flagged, stats
