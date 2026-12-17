"""Bordet ST TNBC (Zenodo 14204217), independent of the Phase 2 single-cell study.

Verify the archived source objects and emit unscored measurements. Run from
the repository root. The optional --fetch switch enables network access.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
import rdata
import requests

from audit.atlas import require
from audit.crosswalk import gene_lookup, resolve
from audit.fetch import LOCK, RAW, check, manifest
from phase3.base import panels
from phase3b.paths import OUT as ROOT, RAW as BASE, EVIDENCE

REFERENCE = EVIDENCE / "wang.json"
VERSION = "14204217"
ARCHIVE = BASE / "wang_Robjects.tar"
SOURCES = {
    "Clinical.tar": (64000, "d896e52e7d50742e9e2f8b086058fc9e"),
    "misc.tar": (14337536, "1ddedb4b3988d6a924fb80072435ac78"),
    "README.md": (8848, "8c23dcc8d83ba542bdf1f3579c4600ba"),
    "Robjects.tar": (3303393280, "838906abd71d3711a919488a11bcd431"),
}
EXPECTED_IDS = {str(i) for i in range(1, 97)} - {"17", "18"}
EPI = ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT14", "KRT5"]


def md5(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def download(path, url, size, expected):
    """Resume incomplete transfers but only accept the exact published bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        pos = temp.stat().st_size if temp.exists() else 0
        if pos == size:
            break
        require(pos < size, "Oversized partial download")
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={pos}-"}
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(45, 180)) as res:
                res.raise_for_status()
                require(res.url.startswith("https://"), "Unexpected redirect")
                if res.status_code == 206:
                    require(res.headers.get("Content-Range") == f"bytes {pos}-{size-1}/{size}",
                            "Incorrect byte range for Wang download")
                else:
                    require(res.status_code == 200, "Unexpected status code")
                    pos = 0
                with temp.open("ab" if pos else "wb") as f:
                    for buf in res.iter_content(1 << 20):
                        f.write(buf)
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (2**attempt))
    require(temp.stat().st_size == size and md5(temp) == expected, "Wrong Zenodo file fingerprint")
    require(not path.exists(), "Concurrent download detected")
    temp.replace(path)


def verify(fetch=False):
    files = {}
    expected_files = json.loads(REFERENCE.read_text(encoding="utf8"))["files"]
    for name, (size, expected) in SOURCES.items():
        path = BASE / ("wang_" + name)
        url = f"https://zenodo.org/records/{VERSION}/files/{name}?download=1"
        if not path.is_file():
            if not fetch:
                raise FileNotFoundError(f"Missing {path}. Run python -m phase3b.wang --fetch")
            print(f"Retrieving {name}", flush=True)
            download(path, url, size, expected)
        require(path.stat().st_size == size and md5(path) == expected, f"Zenodo MD5 failed for {name}")
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        files[name] = {"url": url, "bytes": size, "md5": expected, "sha256": sha}
    require(files == expected_files, "Wang SHA-256 or Zenodo version mismatch")
    return files


def source_ids():
    with tarfile.open(BASE / "wang_Clinical.tar") as t:
        ids = rdata.read_rds(io.BytesIO(t.extractfile("Clinical/ids.RDS").read()))
        clinical = pd.read_excel(io.BytesIO(t.extractfile("Clinical/Clinical.xlsx").read()),
                                 usecols=["ST_TNBC_ID"], dtype=str)
    with tarfile.open(BASE / "wang_misc.tar") as t:
        reg = pd.read_excel(io.BytesIO(t.extractfile("misc/registration.xlsx").read()),
                            dtype=str, usecols=["pts", "fixed", "moving"])
    require(ids.index.is_unique and len(ids) == 281 and ids.notna().all().all(), "Array ID failure")
    require(ids["NGI.Sample.ID"].is_unique and ids["count"].is_unique, "Duplicated source file")
    require((ids.index == ids.slide + "_" + ids.subslide).all(), "Slide identifier mismatch")
    require(clinical.ST_TNBC_ID.is_unique and set(clinical.ST_TNBC_ID) == set(ids.id) == EXPECTED_IDS,
            "Clinical to array ID coverage mismatch")
    require(ids.groupby("id").hasAnnot.sum().eq(1).all(), "Expected one annotated capture per ID")
    require(reg.moving.is_unique and reg.fixed.nunique() == 94 and len(reg) == 186 and
            reg.fixed.map(ids.id).eq(reg.pts).all() and reg.moving.map(ids.id).eq(reg.pts).all(),
            "Registration links cross patients")
    require(set(ids.index) - set(reg.fixed) - set(reg.moving) == {"CN17_E2"}, "Registration coverage")
    ids.index.name = "section_id"
    ids["sample_id"] = ids.id
    ids["registration_fixed"] = ids.index.isin(reg.fixed)
    ids["registration_moving"] = ids.index.isin(reg.moving)
    ids["original_numeric_id"] = ids.ID.str.extract(r"^\s*Sample\s*(\d+)\s*$", expand=False)
    ids["label_conflict"] = ids.original_numeric_id.ne(ids.id)
    require(set(ids.index[ids.label_conflict]) == {"CN2_C2", "CN2_E2"}, "Changed source ID correction")
    return ids


def read_counts(blob, sample_id, genes):
    """Align each local matrix row to the corresponding slide within the same object."""
    obj = rdata.read_rds(io.BytesIO(blob))
    require(set(obj) == {"cnts", "spots"}, "Unexpected counts RDS structure")
    counts, spots = obj["cnts"], obj["spots"]
    axis = pd.Index(counts.coords["dim_1"].values)
    positions = counts.coords["dim_0"].values
    require(axis.is_unique and axis.notna().all(), f"Duplicate gene in {sample_id}")
    local = spots.x.astype(str) + "x" + spots.y.astype(str)
    require(np.array_equal(positions, local.to_numpy()) and spots.index.is_unique and
            (spots.index == spots.slide + "." + local).all(), f"Spot axis mismatch in {sample_id}")
    require(spots.notna().all().all() and np.isfinite(spots.drop(columns="slide")).all().all(),
            f"Invalid coordinates in {sample_id}")
    values = counts.values
    total = np.zeros(len(spots), dtype=np.int64)
    detected = np.zeros(len(spots), dtype=np.int64)
    for first in range(0, len(axis), 1024):
        slab = values[:, first:first+1024]
        require(np.isfinite(slab).all() and slab.min() >= 0 and np.equal(slab, np.floor(slab)).all(),
                f"Uncorrected values are not counts for {sample_id}")
        total += slab.sum(axis=1, dtype=np.int64)
        detected += np.count_nonzero(slab, axis=1)
    selected = pd.DataFrame(index=spots.index)
    for gene in genes:
        if gene in axis:
            selected[gene] = values[:, axis.get_loc(gene)].astype(np.int64)
        else:
            selected[gene] = pd.array([pd.NA]*len(spots), dtype="Int64")
    result = spots.rename(columns={"slide": "section_id"}).copy()
    result["spot_id"] = spots.index
    result["sample_id"] = sample_id
    result["total"] = total
    result["genes_detected"] = detected
    result = result.join(selected, validate="1:1")
    return result, axis.tolist()


def count_job(job):
    """Only one count matrix per worker, regardless of sample count."""
    path, sample, offset, length, genes = job
    with Path(path).open("rb") as f:
        f.seek(offset)
        blob = f.read(length)
    require(len(blob) == length, "Incomplete count object")
    result, axis = read_counts(blob, sample, genes)
    return sample, result, axis, hashlib.sha256(blob).hexdigest()


def member_map(path):
    files = {}
    with tarfile.open(path, "r:") as t:
        for m in t:
            if not m.isfile():
                continue
            require(m.name not in files, f"Duplicate archive member {m.name}")
            files[m.name] = (m.offset_data, m.size)
    return files


def count_objects(path, files, jobs):
    from concurrent.futures import ProcessPoolExecutor

    prefix = "Robjects/countsNonCorrected/"
    expected = {prefix + "TNBC" + key + ".RDS" for key in EXPECTED_IDS}
    require({k for k in files if k.startswith(prefix)} == expected, "Unexpected count object list")
    genes = list(dict.fromkeys(panels()[1] + EPI))
    tasks = [(path, key, *files[f"{prefix}TNBC{key}.RDS"], genes) for key in sorted(EXPECTED_IDS, key=int)]
    if jobs == 1:
        data = list(map(count_job, tasks))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            data = []
            for i, result in enumerate(pool.map(count_job, tasks), 1):
                data.append(result)
                if i % 10 == 0:
                    print(f"Read {i} Wang TNBC count matrices", flush=True)
    spots = pd.concat([d[1] for d in data], ignore_index=True)
    axes = {sample: axis for sample, _, axis, _ in data}
    hashes = {sample: digest for sample, _, _, digest in data}
    return spots, axes, hashes


def gene_table(axes):
    key = "atlas/hgnc_complete_set_2026-12-04.tsv"
    check(RAW / key, manifest(["atlas"])[key], json.loads(LOCK.read_text(encoding="utf8"))["files"][key])
    ref = pd.read_csv(RAW / key, sep="\t", dtype=str, keep_default_na=False)
    lookup = gene_lookup(ref)
    labels = sorted(set().union(*(set(x) for x in axes.values())))
    genes = pd.DataFrame([resolve(lookup, g) for g in labels], columns=["hgnc_id", "mapping"])
    genes.insert(0, "symbol", labels)
    genes["reference_symbol"] = genes.hgnc_id.map(ref.set_index("hgnc_id").symbol).fillna("")
    genes["one_to_one"] = genes.hgnc_id.ne("") & ~genes.hgnc_id.duplicated(keep=False)
    included = pd.DataFrame({k: genes.symbol.isin(axis) for k, axis in axes.items()})
    genes["n_samples"] = included.sum(axis=1)
    genes["requested"] = genes.symbol.isin(panels()[1] + EPI)
    return genes


def tsv(data, name):
    kwargs = {"compression": {"method": "gzip", "mtime": 0, "compresslevel": 3}} if name.endswith(".gz") else {}
    data.to_csv(ROOT / name, sep="\t", index=False, lineterminator="\n", **kwargs)


def check_sections(spots, ids):
    """Cross-study numbering, slide registration and donor keys are not interchangeable."""
    require(spots.spot_id.is_unique, "Spot repeated in multiple arrays")
    require(set(ids.index) - set(spots.section_id) == {"CN17_E2"} and
            set(spots.section_id) <= set(ids.index), "Unexplained section difference")
    require(spots.section_id.map(ids.id).eq(spots.sample_id).all(), "Section assigned to wrong case")
    require(set(spots.sample_id) == EXPECTED_IDS, "Count and clinical IDs differ")
    annotated = ids[ids.hasAnnot]
    require(set(annotated.index) <= set(spots.section_id), "Annotated section missing from counts")
    require(set(ids.index[ids.hasAnnot != ids.registration_fixed]) == {"CN26_D1", "CN26_C1"},
            "Changed annotation and registration coverage")
    require(not spots.duplicated(["section_id", "x", "y"]).any(), "Nonunique section and grid location")


def save_counts(spots, axes, hashes):
    ROOT.mkdir(parents=True, exist_ok=True)
    genes = gene_table(axes)
    tsv(genes, "wang_genes.tsv")
    tsv(spots, "wang_counts.tsv.gz")
    (ROOT / "wang_members.json").write_text(json.dumps(hashes, sort_keys=True, indent=2), encoding="utf8")


def load_counts():
    """Use string sample IDs, preserve exact float representation and missing measurements."""
    data = pd.read_csv(ROOT / "wang_counts.tsv.gz", sep="\t", float_precision="round_trip",
                       dtype={"sample_id": str, "section_id": str, "spot_id": str})
    genes = pd.read_csv(ROOT / "wang_genes.tsv", sep="\t", keep_default_na=False)
    require(genes.symbol.is_unique and set(genes.loc[genes.requested, "symbol"]) == set(panels()[1]+EPI),
            "Requested features are absent or ambiguously labeled")
    return data, genes


def summarize_sections(spots, ids):
    n = spots.groupby("section_id", sort=False).agg(
        spots=("spot_id", "size"), median_total=("total", "median"), counts=("total", "sum"),
        median_genes=("genes_detected", "median"), annotated_spots=("has_annotation", "sum"))
    columns = ["sample_id", "slide", "subslide", "NGI.Sample.ID", "count", "hasAnnot", "ID",
               "label_conflict", "registration_fixed", "registration_moving"]
    frame = ids[columns].join(n, how="left", validate="1:1").reset_index()
    for col in ["spots", "counts", "annotated_spots"]:
        frame[col] = frame[col].fillna(0).astype("int64")
    tsv(frame, "wang_sections.tsv")
    require(frame.spots.sum() == len(spots) and frame.counts.sum() == spots.total.sum(),
            "Section totals mismatch")
    return frame


HISTOLOGY = [
    "Nothing", "Tumor", "Necrosis", "Fat tissue", "Low TIL stroma", "Vessels", "Artefacts",
    "Lactiferous duct", "High TIL stroma", "in situ", "Lymphoid nodule", "Hole (whitespace)",
    "Lymphocyte", "Stroma cell", "Nerve", "Heterologous elements", "Acellular stroma", "Tumor region",
]


def annotations(ids, files):
    """Each case has one annotated capture. The annotation RDS slide field is empty."""
    sections = ids[ids.hasAnnot].reset_index().set_index("sample_id").section_id
    prefix = "Robjects/annotsBySpot/"
    expected = {prefix + "TNBC" + key + ".RDS" for key in EXPECTED_IDS}
    require({k for k in files if k.startswith(prefix)} == expected, "Annotation member mismatch")
    annotations = []
    with ARCHIVE.open("rb") as stream:
        for key, section in sections.items():
            pos, size = files[f"{prefix}TNBC{key}.RDS"]
            stream.seek(pos)
            obj = rdata.read_rds(io.BytesIO(stream.read(size)))
            mat, spots = obj["annots"], obj["spots"]
            data = mat.values
            local = spots.x.astype(str) + "x" + spots.y.astype(str)
            require(spots.slide.isna().all() and spots.index.is_unique and
                    np.array_equal(spots.index.to_numpy(), local.to_numpy()) and
                    np.array_equal(spots.index.to_numpy(), mat.coords["dim_0"].values),
                    f"Invalid annotation keys in {key}")
            require(mat.coords["dim_1"].values.tolist() == HISTOLOGY and
                    np.issubdtype(data.dtype, np.integer) and data.min() >= 0 and
                    (data.sum(axis=1) > 0).all(), f"Invalid pixel counts for {key}")
            frame = spots.drop(columns="slide").copy()
            frame["spot_id"] = section + "." + local
            frame["sample_id"] = key
            frame["section_id"] = section
            frame[["hist_" + k for k in HISTOLOGY]] = data
            annotations.append(frame)
    return pd.concat(annotations, ignore_index=True)


def attach_annotations(spots, hist, ids):
    keys = ["sample_id", "section_id", "spot_id"]
    check_sections(spots, ids)
    expected = spots.section_id.map(ids.hasAnnot)
    require(hist.spot_id.is_unique and set(spots.loc[expected, "spot_id"]) == set(hist.spot_id),
            "Annotation and count spots differ")
    out = spots.merge(hist, on=keys, how="left", suffixes=("", "_hist"), indicator=True,
                      sort=False, validate="1:1")
    out["has_annotation"] = out.pop("_merge").eq("both")
    require(np.array_equal(expected, out.has_annotation), "Mismatch between sample or section keys")
    for col in ("x", "y", "new_x", "new_y", "pixel_x", "pixel_y"):
        new = out.pop(col + "_hist")
        require(np.allclose(out.loc[expected, col], new[expected], atol=1e-7, rtol=0),
                f"Annotation and count coordinates disagree for {col}")
    for name in HISTOLOGY:
        out["hist_" + name] = out["hist_" + name].astype("Int64")
    return out


def check_genes(genes, spots):
    """Corroborate requested names against the named PB vector, without collapsing it."""
    with tarfile.open(BASE / "wang_misc.tar") as t:
        raw = t.extractfile("misc/geneMap.RDS").read()
    # High-level R conversion loses the names attribute on a named character vector.
    obj = rdata.parser.parse_data(raw, extension=".rds").object
    labels = [entry.value.decode() for entry in obj.attributes.value[0].value]
    pb = obj.value[labels.index("PB")]
    before = [entry.value.decode() for entry in pb.attributes.value[0].value]
    after = [entry.value.decode() if entry.value else "" for entry in pb.value]
    mapping = pd.Series(after, index=before)
    require(mapping.index.is_unique and set(before) == set(genes.symbol), "Different gene inventory")
    chosen = genes[genes.requested]
    require(chosen.one_to_one.all() and chosen.mapping.eq("approved_symbol").all() and
            chosen.symbol.eq(chosen.reference_symbol).all(), "Nonunique or outdated requested symbol")
    for name in chosen.symbol:
        require(mapping.loc[name] == name and (mapping == name).sum() == 1, f"Uncertain gene label {name}")
        missing = spots[name].isna()
        require((missing == (spots.sample_id.eq("76") & (name == "KRT14"))).all(),
                f"Changed feature coverage {name}")
        require(spots.loc[~missing, "sample_id"].nunique() == chosen.loc[chosen.symbol.eq(name), "n_samples"].item(),
                f"Sample coverage mismatch {name}")
    return {"union": len(genes), "present_all": int(genes.n_samples.eq(94).sum()),
            "mapping": genes.mapping.value_counts().to_dict(), "requested": len(chosen),
            "missing_by_sample": {"76": ["KRT14"]}}


def finish(files, inputs):
    ids = source_ids()
    spots, genes = load_counts()
    spots["KRT14"] = spots.KRT14.astype("Int64")
    check_sections(spots, ids)
    hist = annotations(ids, files)
    spots = attach_annotations(spots, hist, ids)
    require(len(spots) == 270310 and len(hist) == 96706, "Unexpected spot denominators")
    inventory = check_genes(genes, spots)
    frame = summarize_sections(spots, ids)
    tsv(spots, "wang_spots.tsv.gz")
    summary = {
        "source": "Bordet ST TNBC, 10.5281/zenodo." + VERSION,
        "files": inputs, "sample_ids": int(spots.sample_id.nunique()),
        "count_matrices": len(EXPECTED_IDS), "annotation_matrices": len(EXPECTED_IDS),
        "subarrays_registered_in_ids": len(ids), "subarrays_in_counts": int(spots.section_id.nunique()),
        "absent_from_counts": sorted(set(ids.index) - set(spots.section_id)),
        "annotated_subarrays": int(hist.section_id.nunique()),
        "label_conflicts": sorted(ids.index[ids.label_conflict].tolist()),
        "annotation_vs_registration_fixed": sorted(ids.index[ids.hasAnnot.ne(ids.registration_fixed)].tolist()),
        "spots": len(spots), "annotated_spots": len(hist), "histology_categories": HISTOLOGY,
        "repeated_local_keys_within_case": int(spots.duplicated(["sample_id", "x", "y"]).sum()),
        "count_sum": int(frame.counts.sum()), "minimum_spot_count": int(spots.total.min()),
        "maximum_spot_count": int(spots.total.max()), "genes": inventory,
    }
    require(summary == json.loads(REFERENCE.read_text(encoding="utf8")),
            "Wang source audit differs from the frozen inventory")
    print("Verified", len(spots), "spots, including", len(hist), "with direct histology")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Retrieve missing Zenodo files")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1,
                        help="Concurrent matrix readers, allow several GB of RAM per worker")
    args = parser.parse_args()
    inputs = verify(args.fetch)
    files = member_map(ARCHIVE)
    save_counts(*count_objects(ARCHIVE, files, args.jobs))
    finish(files, inputs)


if __name__ == "__main__":
    main()
