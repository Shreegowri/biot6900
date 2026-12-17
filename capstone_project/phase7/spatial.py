"""Paired pathology contrasts for the unchanged transferred lineage panels.

Run python -m phase7.spatial [--jobs 4] from the root after Phase 3B and
Phase 7 transfer. Only the annotated section contributes to each comparison.
A local count cache can be reused with --cached after checksum validation.
No outcomes are read. A regional RNA difference cannot identify a cell of
origin. No sample identifiers or spot-specific measurements are released.
"""
import os
for key in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
import warnings

import numpy as np
import pandas as pd
import rdata

from audit.atlas import require
from phase3b import wang
from phase3b.verify import validate
from phase6.spatial import (FILES, INPUT, IDS, TARGETS, EVIDENCE, MIN_SPOTS, measure,
                            _check_targets, _regions, _verify_previous)

OUT = Path("work/phase7")
CACHE = OUT / "spatial_raw.npz"
ANCHORS = ["total", "genes_detected", "FAP", "LRRC15"]
KEY = "wang_members.json"


def panels():
    table = pd.read_csv(OUT/"transfer.tsv", sep="\t")
    table = table[~table.panel.str.startswith("nmf_global_")]
    require(table.gene.notna().all() and not table.gene.isin(TARGETS).any()
            and not table.duplicated(["panel", "gene"]).any()
            and not table.duplicated(["panel", "rank"]).any(), "Invalid spatial panel input")
    return {s: g.sort_values("rank").gene.tolist() for s, g in table.groupby("panel")}


def mapping(requested, genes):
    valid = genes[genes.one_to_one & genes.hgnc_id.ne("") &
                  genes.mapping.isin(["approved_symbol", "previous_symbol"]) &
                  genes.reference_symbol.isin(requested)].copy()
    require(valid.reference_symbol.is_unique and valid.hgnc_id.is_unique, "Multiple gene rows")
    return dict(zip(valid.reference_symbol, valid.symbol))


def read_one(job):
    args, expected = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        sample, frame, axis, digest = wang.count_job(args)
    require(digest == expected and sample == args[1], "Mismatched RDS digest")
    names = args[-1]
    present = [g for g in names if g in axis]
    missing = [g for g in names if g not in axis]
    require(frame[present].notna().all().all() and frame[missing].isna().all().all(),
            "Inconsistent per-sample gene coverage")
    x = frame[["total", "genes_detected", *names]].to_numpy(dtype=np.int64, na_value=-1)
    require(x.max() < 2**31 and x.min() >= -1 and frame.sample_id.eq(sample).all(),
            "Invalid count range or sample")
    return sample, frame[IDS].reset_index(drop=True), x.astype(np.int32)


def extract(raw, mapped, jobs):
    files = wang.member_map(wang.ARCHIVE)
    hashes = json.loads((INPUT/KEY).read_text(encoding="utf8"))
    prefix = "Robjects/countsNonCorrected/"
    require({s for s in files if s.startswith(prefix)} ==
            {f"{prefix}TNBC{i}.RDS" for i in wang.EXPECTED_IDS}
            and set(hashes) == wang.EXPECTED_IDS, "Count object inventory differs")
    names = ["FAP", "LRRC15", *sorted(mapped.values())]
    tasks = [((wang.ARCHIVE, i, *files[f"{prefix}TNBC{i}.RDS"], names), hashes[i])
             for i in sorted(hashes, key=int)]
    matrix = np.empty((len(raw), len(names)-2), dtype=np.int32)
    axis = pd.Index(raw.spot_id)
    require(axis.is_unique and axis.notna().all(), "Ambiguous spot ID")
    seen = np.zeros(len(axis), bool)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for n, (sample, keys, counts) in enumerate(pool.map(read_one, tasks), 1):
            idx = axis.get_indexer(keys.spot_id)
            require(keys.spot_id.is_unique and (idx >= 0).all() and not seen[idx].any(),
                    "Spot ID missing or already attached")
            section = raw.iloc[idx]
            require(section.sample_id.eq(sample).all() and
                    np.array_equal(section[IDS].to_numpy(), keys[IDS].to_numpy()),
                    "Section, specimen or spot key differs")
            np.testing.assert_array_equal(counts[:, :len(ANCHORS)], section[ANCHORS].to_numpy())
            matrix[idx] = counts[:, len(ANCHORS):]
            seen[idx] = True
            if n % 10 == 0 or n == 94:
                print(f"Verified {n}/94 count matrices", flush=True)
    require(seen.all(), "Incomplete specimen coverage")
    np.savez_compressed(CACHE, values=matrix, symbols=names[2:],
                        spots=raw.spot_id.to_numpy(dtype=str))
    CACHE.with_suffix(".sha256").write_text(digest(CACHE), encoding="ascii")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(jobs, cached):
    validate([*FILES, KEY])
    raw = pd.read_csv(INPUT/FILES[0], sep="\t", dtype={k: str for k in IDS})
    genes = pd.read_csv(INPUT/FILES[1], sep="\t", keep_default_na=False)
    blocks = panels()
    mapped = mapping(set().union(*blocks.values()), genes)
    if not cached:
        extract(raw, mapped, jobs)
    return raw, genes, blocks, mapped



def confirm_mapping(genes, mapped):
    """Cross-check unique current or previous symbols against the PB map by HGNC ID."""
    from audit.crosswalk import gene_lookup, resolve
    from audit.fetch import check, LOCK, RAW, manifest
    key = "atlas/hgnc_complete_set_2026-12-04.tsv"
    check(RAW/key, manifest(["atlas"])[key], json.loads(LOCK.read_text(encoding="utf8"))["files"][key])
    hgnc = gene_lookup(pd.read_csv(RAW/key, sep="\t", dtype=str, keep_default_na=False))
    misc = wang.BASE/"wang_misc.tar"
    expected = json.loads(wang.REFERENCE.read_text(encoding="utf8"))["files"]["misc.tar"]
    require(digest(misc) == expected["sha256"], "Recheck author mapping")
    with tarfile.open(misc) as archive:
        raw = archive.extractfile("misc/geneMap.RDS").read()
    obj = rdata.parser.parse_data(raw, extension=".rds").object
    labels = [entry.value.decode() for entry in obj.attributes.value[0].value]
    pb = obj.value[labels.index("PB")]
    before = [entry.value.decode() for entry in pb.attributes.value[0].value]
    after = [entry.value.decode() if entry.value else "" for entry in pb.value]
    ids = pd.Series([resolve(hgnc, s)[0] for s in after], index=before)
    require(ids.index.is_unique and set(before) == set(genes.symbol), "Author gene map differs")
    hg = genes.set_index("symbol").hgnc_id
    return {name: s for name, s in mapped.items()
            if ids.at[s] == hg.at[s] == resolve(hgnc, name)[0] and (ids == hg.at[s]).sum() == 1}


def matrices(raw, genes, mapped):
    require(CACHE.with_suffix(".sha256").read_text(encoding="ascii") == digest(CACHE),
            "Count cache changed")
    with np.load(CACHE, allow_pickle=False) as source:
        names = list(source["symbols"])
        require(names == sorted(mapped.values()) and np.array_equal(source["spots"], raw.spot_id),
                "Cache axes disagree")
        counts = pd.DataFrame(source["values"], index=raw.index, columns=names)
    require(counts.shape == (len(raw), len(mapped)) and counts.values.min() >= -1,
            "Invalid count cache")
    present = counts.ge(0).groupby(raw.sample_id)
    availability = present.all()
    pd.testing.assert_frame_equal(availability, present.any())
    np.testing.assert_array_equal(availability.sum(axis=0), genes.set_index("symbol").loc[names, "n_samples"])
    for s in set(raw) & set(counts):
        np.testing.assert_array_equal(counts[s], raw[s].fillna(-1))
    mapped = confirm_mapping(genes, mapped)
    inverse = {s: name for name, s in mapped.items()}
    return (counts[list(inverse)].rename(columns=inverse),
            availability[list(inverse)].rename(columns=inverse))


def arms(data, hist):
    """Fixed, mutually exclusive regions per comparison, independent of expression."""
    from phase3b.spatial import TISSUE
    tissue = hist[sorted(TISSUE)].sum(axis=1)
    require(hist.index.equals(data.index) and (tissue > 0).all(), "Histology key drift")
    stroma = data.stromal_fraction.ge(.5)
    tumor = data.tumor_fraction.ge(.5)
    high = 2*hist["High TIL stroma"] >= tissue
    low = 2*hist["Low TIL stroma"] >= tissue
    vessel = hist.Vessels.gt(0)
    return {"stroma_minus_tumor": (stroma & ~tumor, tumor & ~stroma),
            "tumor_minus_stroma": (tumor & ~stroma, stroma & ~tumor),
            "high_minus_low_TIL": (high & ~low, low & ~high),
            "vessel_minus_none": (vessel, ~vessel)}


def aggregate(data, regions, counts, availability, blocks):
    direction = {"caf": "stroma_minus_tumor", "epithelial": "tumor_minus_stroma",
                 "b": "high_minus_low_TIL", "tnk": "high_minus_low_TIL",
                 "myeloid": "high_minus_low_TIL", "endo": "vessel_minus_none",
                 "mural": "vessel_minus_none"}
    specs = pd.Index(data.sample_id.unique())
    require(specs.is_unique and set(specs) == set(availability.index),
            "Incomplete spatial count validation")
    labels = data.sample_id
    out = []
    for panel, genes in sorted(blocks.items()):
        lineage = panel.split("_")[1]
        contrast = direction[lineage]
        left, right = regions[contrast]
        require(not (left & right).any() and left.index.equals(data.index)
                and right.index.equals(data.index), "Regional classifications overlap")
        good = ((left.groupby(labels).sum() >= MIN_SPOTS) &
                (right.groupby(labels).sum() >= MIN_SPOTS))
        missing = sorted(set(genes) - set(availability))
        complete = (availability.reindex(index=good.index, columns=genes, fill_value=False)
                    .all(axis=1))
        eligible = complete & good
        use = labels.isin(good.index[eligible])
        a, b = left & use, right & use
        row = dict(panel=panel, contrast=contrast, genes=len(genes), missing=",".join(missing),
                   specimens=len(good), region_supported=int(good.sum()),
                   panel_complete=int(complete.sum()), eligible=int(eligible.sum()),
                   left_spots=int(a.sum()), right_spots=int(b.sum()),
                   positive=0, negative=0, zero=0, median=np.nan, q25=np.nan, q75=np.nan)
        if not eligible.any():
            row["status"] = "no_region_pairs" if not good.any() else "missing_genes"
            out.append(row)
            continue
        ix = data.index[a | b]
        x = counts.loc[ix, genes].to_numpy(dtype=np.float64)
        depth = data.loc[ix, "depth"].to_numpy(dtype=np.float64)
        require(np.isfinite(x).all() and (x >= 0).all() and (depth > 0).all(),
                "Unmeasured gene in spatial panel")
        score = pd.Series(np.log1p(10000*x/depth[:, None]).mean(axis=1), index=ix)
        means = score.groupby([labels.loc[ix], a.loc[ix]]).mean().unstack()
        change = means[True] - means[False]
        require(set(change.index) == set(good.index[eligible]) and change.notna().all(),
                "Regional alignment changed")
        # Independent check using per-gene means of the log-normalized signal.
        sep = np.log1p(counts.loc[ix, genes].div(data.loc[ix, "depth"], axis=0) * 10000)
        def side(mask):
            hit = ix[mask.loc[ix]]
            return sep.loc[hit].groupby(labels.loc[hit]).mean().mean(axis=1)
        np.testing.assert_allclose(change, (side(a) - side(b)).loc[change.index], atol=1e-12, rtol=0)
        row.update(status="descriptive", positive=int((change > 0).sum()),
                   negative=int((change < 0).sum()), zero=int((change == 0).sum()),
                   median=change.median(), q25=change.quantile(.25), q75=change.quantile(.75))
        out.append(row)
    return pd.DataFrame(out)


def analyze(raw, genes, blocks, mapped):
    refs = pd.read_csv(INPUT/FILES[2], sep="\t", dtype={"sample_id": str}, index_col="section_id")
    previous = pd.read_csv(INPUT/FILES[3], sep="\t", dtype={"sample_id": str})
    depth = _check_targets(raw, genes)
    data, audit = measure(raw, genes, refs)
    frozen = json.loads((EVIDENCE/"spatial.json").read_text(encoding="utf8"))
    require(audit == frozen["audit"] and not frozen["verified_patient_key"],
            "Pathology QC or specimen independence changed")
    pd.testing.assert_frame_equal(data[IDS], raw.loc[data.index, IDS])
    np.testing.assert_array_equal(data.depth, depth.loc[data.index])
    _, flow = _regions(data)
    old = _verify_previous(flow, previous)
    require(len(old) == frozen["eligible"] and len(flow) == 94, "Regional support changed")
    hist = raw.loc[data.index].filter(regex=r"^hist_").rename(columns=lambda s: s[5:])
    regions = arms(data, hist)
    counts, availability = matrices(raw, genes, mapped)
    summary = aggregate(data, regions, counts, availability, blocks)
    summary.to_csv(OUT/"spatial.tsv", sep="\t", index=False, float_format="%.15g", lineterminator="\n")
    print(summary[["panel", "status", "region_supported", "eligible", "positive", "median"]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    analyze(*prepare(args.jobs, args.cached))
