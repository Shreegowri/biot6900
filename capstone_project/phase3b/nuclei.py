"""Fetch only Fu Figure 1 GEX and lineage files. Validate without running archive code."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import struct
import time
import zlib

from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix

from audit.atlas import require
from audit.crosswalk import gene_lookup, resolve
from audit.fetch import LOCK, RAW as STUDY_RAW, check, manifest
from phase3.base import panels
from phase3b.paths import RAW, OUT

URL = "https://zenodo.org/records/15799566/files/Source%20Data.zip?download=1"
ZIP_BYTES = 4870687839
PREFIX = "Source Data/Figure1/"
H5AD = RAW / "gex_all.h5ad"
CSV = RAW / "GEX_OBS_Lineage.csv"


@dataclass(frozen=True)
class Entry:
    offset: int
    header_bytes: int
    compressed: int
    size: int
    crc: int
    sha256: str


# Central directory lengths, offsets and CRC-32, plus independently recorded
# decompressed SHA-256 digests. The H5AD member has a ZIP64 size field.
FILES = {
    H5AD: Entry(217528438, 98, 864069622, 4796606570, 0x94FEDB12,
                "328ffac1e1162c960840c0edebba514b81b5f72c803d472d954100da59bbd17f"),
    CSV: Entry(1083334918, 101, 1767625, 23611868, 0x2D6BDFFE,
               "dc0da544e41f968136c78bfe716ed67c0316e2ee291dfa260cd775ce44ac41cc"),
}


def validate(path, entry):
    require(path.stat().st_size == entry.size, f"Changed file length for {path.name}")
    sha, crc = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
            crc = zlib.crc32(chunk, crc)
    require(crc == entry.crc and sha.hexdigest() == entry.sha256,
            f"Changed Fu GEX file {path}. Inspect before using.")


def retrieve(path, entry):
    end = entry.offset + entry.header_bytes + entry.compressed - 1
    headers = {"Range": f"bytes={entry.offset}-{end}", "Accept-Encoding": "identity"}
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(URL, headers=headers, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        require(response.url.startswith("https://") and response.status_code == 206 and
                response.headers.get("Content-Range") == f"bytes {entry.offset}-{end}/{ZIP_BYTES}",
                "Expected the pinned byte range from the Fu ZIP archive")
        header = response.raw.read(entry.header_bytes)
        magic, _, flags, mode, *_, namelen, extralen = struct.unpack_from("<4s5H3I2H", header)
        require(magic == b"PK\x03\x04" and mode == 8 and flags == 8 and
                30 + namelen + extralen == entry.header_bytes and
                header[30:30+namelen].decode("utf8") == PREFIX + path.name,
                "ZIP local header has changed")
        inflater = zlib.decompressobj(-15)
        compressed = 0
        with tmp.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1 << 20):
                compressed += len(chunk)
                block = inflater.decompress(chunk)
                require(output.tell() + len(block) <= entry.size, "Unexpected member length")
                output.write(block)
            require(inflater.eof and not inflater.unused_data and compressed == entry.compressed,
                    "Incomplete ZIP member")
    validate(tmp, entry)
    require(not path.exists(), "Concurrent Fu data retrieval")
    tmp.replace(path)


def prepare(fetch=False):
    """Verify pinned bytes before reading, returning the H5AD and CSV paths."""
    for path, entry in FILES.items():
        if path.exists():
            validate(path, entry)
            continue
        if not fetch:
            raise FileNotFoundError(f"{path} absent. Run python -m phase3b.nuclei --fetch")
        RAW.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                retrieve(path, entry)
                break
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
                time.sleep(3 * 2**attempt)
    return H5AD, CSV


def labeled(obs, labels):
    """Reindex exact composite cell identifiers. Never align CSV and H5AD by row order."""
    require(obs.index.is_unique and labels.index.is_unique and
            len(labels.index.difference(obs.index)) == 0, "Unresolved or repeated Fu identifier")
    require(labels.columns.tolist() == ["Sample_Short", "Sample", "Compartment", "Lineage"] and
            labels.ne("").all().all() and labels.notna().all().all(), "Invalid lineage fields")
    require(obs.index.to_series().str.split("_", n=1).str[1].eq(
        obs.Sample.astype(str) + "_" + obs.Batch.astype(str)).all(), "Sample or batch ID disagreement")
    samples = labels[["Sample", "Sample_Short"]].drop_duplicates()
    require(samples.Sample.is_unique and samples.Sample_Short.is_unique and len(samples) == 40 and
            set(obs.Sample) == set(samples.Sample), "Ambiguous Fu sample aliases")
    require(samples.Sample_Short.str.fullmatch(r"P[0-9]{2}\.T[0-9]+").all() and
            samples.Sample_Short.str.split(".").str[0].nunique() == 20, "Changed Fu case IDs")
    present = obs.index.isin(labels.index)
    require(obs.loc[~present, "Sample"].value_counts().loc[lambda n: n > 0].to_dict() ==
            {"CCG1112_12_T1_A": 80}, "Unexplained absence from the Fu lineage table")
    keep = labels.loc[obs.index[present]].copy()
    require(keep.Sample.eq(obs.loc[present, "Sample"].astype(str)).all(), "Cell/sample conflict")
    require(keep.Lineage.nunique() == 13 and keep.Lineage.eq("CAF").sum() == 47964 and
            keep.loc[keep.Lineage.eq("CAF"), "Compartment"].eq("Stromal").all(), "Changed CAF labels")
    return present, keep


def gene_indices(symbols, genes):
    key = "atlas/hgnc_complete_set_2026-12-04.tsv"
    check(STUDY_RAW/key, manifest(["atlas"])[key],
          json.loads(LOCK.read_text(encoding="utf8"))["files"][key])
    hgnc = pd.read_csv(STUDY_RAW/key, sep="\t", dtype=str, keep_default_na=False)
    lookup = gene_lookup(hgnc)
    require(symbols.is_unique and len(set(genes)) == len(genes) == 29 and
            set(genes) <= set(symbols), "Gene name missing or duplicated")
    ids = pd.DataFrame([resolve(lookup, name) for name in symbols],
                       columns=["hgnc_id", "mapping"], index=symbols)
    require(ids.loc[genes, "mapping"].eq("approved_symbol").all() and
            not ids.hgnc_id.duplicated(keep=False).loc[genes].any(), "Ambiguous selected HGNC symbol")
    return symbols.get_indexer(genes)


def inspect_counts(matrix, obs, columns, n_genes, block=2048):
    """Audit every sparse entry including unassigned cells and all unselected genes."""
    n = len(obs)
    require(matrix.attrs["encoding-type"] == "csr_matrix" and
            tuple(matrix.attrs["shape"]) == (n, n_genes), "Incorrect sparse matrix axes")
    ptr = matrix["indptr"][:].astype(np.int64)
    detected = np.diff(ptr)
    require(ptr.shape == (n + 1,) and ptr[0] == 0 and
            ptr[-1] == len(matrix["data"]) == len(matrix["indices"]) and (detected > 0).all(),
            "Invalid sparse index or empty row")
    require(np.array_equal(detected, obs.n_genes_by_counts) and np.array_equal(detected, obs.n_genes),
            "Detected genes do not match Fu metadata")
    total = np.zeros(n, dtype=np.int64)
    kept = np.zeros((n, len(columns)), dtype=np.int64)
    for start in range(0, n, block):
        end = min(start+block, n)
        sl = slice(ptr[start], ptr[end])
        vals, cols = matrix["data"][sl], matrix["indices"][sl]
        require(np.isfinite(vals).all() and vals.min() > 0 and np.equal(vals, np.floor(vals)).all(),
                "Expected finite positive integer count entries")
        require(cols.min() >= 0 and cols.max() < n_genes, "Invalid gene coordinate")
        part = csr_matrix((vals, cols, ptr[start:end+1] - ptr[start]), shape=(end-start, n_genes))
        require(part.has_canonical_format, "Duplicated or unordered Fu coordinates")
        total[start:end] = part.sum(axis=1, dtype=np.int64).A1
        kept[start:end] = part[:, columns].toarray()
    require(np.array_equal(total, obs.total_counts) and np.array_equal(total, obs.n_counts),
            "Fu library totals differ from the full expression axis")
    require(np.all(kept.sum(axis=1) <= total), "Panel counts exceed total")
    return total, kept


def extract(fetch=False):
    """Validate, then write raw counts for labeled cells. No scoring or clinical joins."""
    h5ad, csv = prepare(fetch)
    labels = pd.read_csv(csv, index_col=0, dtype=str, keep_default_na=False)
    genes = panels()[1]
    with h5py.File(h5ad, "r") as h:
        obs = read_elem(h["obs"])
        symbols = read_elem(h["var"]).index
        require((len(obs), len(symbols)) == (249459, 36601) and len(labels) == 249379,
                "Changed Fu matrix or annotation shape")
        mask, anno = labeled(obs, labels)
        ix = gene_indices(symbols, genes)
        total, counts = inspect_counts(h["X"], obs, ix, len(symbols))
    require(int(total.sum()) == 736244048, "Changed full Fu count sum")
    d = anno[["Sample_Short", "Sample", "Lineage"]].copy()
    d["total"] = total[mask]
    d[genes] = counts[mask]
    d.index.name = "cell_id"
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT/"fu_cells.tsv.gz", sep="\t", lineterminator="\n",
             compression={"method": "gzip", "mtime": 0, "compresslevel": 3})
    report = {"full_nuclei": len(obs), "assigned": len(d), "unassigned_P12_T1": int((~mask).sum()),
              "samples": int(d.Sample.nunique()), "caf": int(d.Lineage.eq("CAF").sum()),
              "all_counts": int(total.sum()), "assigned_counts": int(d.total.sum()),
              "genes_measured": len(symbols), "requested_genes": len(genes)}
    print(json.dumps(report, sort_keys=True))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Retrieve missing files from source ZIP")
    extract(parser.parse_args().fetch)
