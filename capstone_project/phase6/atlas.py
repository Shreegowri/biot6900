"""Direct RNA measurements of two withheld genes within the corrected discovery CAFs."""
import json
from pathlib import Path

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from audit.atlas import require, patient_key
from audit.fetch import check, LOCK, RAW, manifest
from audit.snapshot import fingerprint
from phase2.input import table, RAW_FILE
from phase2.nmf import RESERVED
from phase3.targets import overlap_weights

WORK = Path("work/phase2/primary")
OUT = Path("work/phase6")
TARGETS = {"FAP": ("ENSG00000078098", "HGNC:3590"), "LRRC15": ("ENSG00000172061", "HGNC:20818")}
STUDIES = {"bassez_2021", "gao_2021", "liu_2023", "pal_2021", "tietscher_2023"}
KEYS = ["batch", "donor_id", "patient_id", "author_cell_type", "raw_row"]
AXES = ["pseudotime", "alternate", "reverse"]
SEED = 61215
DRAWS = 10000


def locked(name):
    ref = json.loads(Path("evidence/phase2/fingerprints.json").read_text(encoding="utf8"))
    p = WORK / name
    require(fingerprint(p) == ref["primary/" + name], "Changed Phase 2 " + name)
    if name.endswith(".json"):
        return json.loads(p.read_text(encoding="utf8"))
    return pd.read_csv(p, sep="\t")


def align(obs, exported, subset=False):
    """The complete atlas key is required even if the barcode itself happens to be unique."""
    for x in (obs, exported):
        require(x.index.is_unique and x.raw_row.is_unique and not x.index.hasnans and
                x[KEYS].notna().all().all(), "Duplicated or incomplete cell identity")
        # Phase 1 maps both Pal 0029 tumor keys to the same patient.
        require(np.array_equal(x.patient_id, [patient_key(s, d) for s, d in zip(x.batch, x.donor_id)]),
                "Inconsistent patient namespace")
    require(exported.index.isin(obs.index).all() and (subset or len(obs) == len(exported)),
            "Roster mismatch")
    y = obs.loc[exported.index].copy()
    for c in KEYS:
        require(np.array_equal(y[c].to_numpy(), exported[c].to_numpy()), "Disagreement on " + c)
    return y


def source_counts(obs, mapping):
    """Read raw CSR rows in bounded blocks. Compare both axes before indexing."""
    check(RAW / RAW_FILE, manifest(["atlas"])[RAW_FILE],
          json.loads(LOCK.read_text(encoding="utf8"))["files"][RAW_FILE])
    ids = obs.raw_row.to_numpy(dtype=np.int64)
    require(np.all(np.diff(ids) > 0) and ids.min() >= 0, "Bad source order")
    cols = [mapping.index[mapping.source_id.eq(en)].item() for en, hg in TARGETS.values()]
    with h5py.File(RAW / RAW_FILE) as f:
        require(np.array_equal(read_elem(f["obs/index"])[ids], obs.index.to_numpy()) and
                np.array_equal(read_elem(f["raw/var/_index"]), mapping.source_id.to_numpy()),
                "Raw axes mismatch")
        raw = f["raw/X"]
        ptr = raw["indptr"][:].astype("int64")
        parts = []
        for block in np.unique(ids // 2048):
            rows = ids[ids // 2048 == block]
            i, j = rows[0], rows[-1] + 1
            sl = slice(ptr[i], ptr[j])
            x = csr_matrix((raw["data"][sl], raw["indices"][sl], ptr[i:j+1] - ptr[i]),
                           shape=(j-i, len(mapping)))[rows - i]
            require(np.array_equal(x.sum(axis=1).A1, obs.counts.to_numpy()[ids // 2048 == block]),
                    "Raw depth changed")
            parts.append(x[:, cols].toarray())
    return np.vstack(parts)


def inputs():
    release = locked("nmf_cells.tsv.gz").set_index("atlas_id")
    graph = locked("trajectory_cells.tsv").set_index("atlas_id")
    diag = locked("trajectory.json")
    require(set(TARGETS) == RESERVED and RESERVED <= set(diag["exclude"]) and
            not locked("nmf_loadings.tsv").symbol.isin(RESERVED).any() and
            not locked("trajectory_genes.tsv").isin(RESERVED).any().any(), "Target leakage")
    data = ad.read_h5ad(WORK / "cafs.h5ad")
    mapping = table("crosswalk/atlas_features.tsv.gz")
    var = mapping.loc[mapping.one_to_one.eq("True")].set_index("reference_symbol")
    require(var.index.is_unique and var.index.equals(data.var_names) and var.hgnc_id.is_unique and
            np.array_equal(var[["source_id", "hgnc_id"]], data.var[["source_id", "hgnc_id"]]),
            "Changed feature key")
    for gene, pair in TARGETS.items():
        require(tuple(var.loc[gene, ["source_id", "hgnc_id"]]) == pair, "Ensembl/HGNC mismatch")
    obs = data.obs.copy()
    require(len(obs) == 28452 and obs.patient_id.nunique() == 79 and set(obs.batch) == STUDIES and
            obs.selected_caf.all() and obs.is_caf.all(), "Changed primary CAF population")
    align(obs, release)
    align(obs, graph, True)
    counts = data[:, list(TARGETS)].X.toarray()
    require(np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all() and
            np.array_equal(source_counts(obs, mapping), counts), "Incorrect raw CAF counts")
    obs[list(TARGETS)] = counts
    obs["depth"] = obs.counts - counts.sum(axis=1)
    obs["study_out_score"] = release.study_out_score
    require((obs.depth > 0).all() and np.isfinite(obs.study_out_score).all(), "Bad depth or NMF")
    require(len(graph) == 7498 and graph.connected.dtype == bool and
            all(graph[a].notna().equals(graph.connected) for a in AXES), "Graph support mismatch")
    roots = {}
    for a in AXES:
        root = diag["primary"][a + "_root"]
        roots[a] = diag["primary"][a + "_patient"]
        require(graph.loc[root, "patient_id"] == roots[a] and graph.loc[root, a] == 0 and
                graph.loc[graph.connected, a].between(0, 1).all(), "Bad trajectory root or order")
    return obs, obs.loc[graph.index].join(graph[AXES], validate="1:1"), roots, diag


def split(g, order):
    if order == "study_out_score":
        above = g[order] > g[order].median()
        return g.loc[above], g.loc[~above]
    ranked = g.sort_values(order, ascending=order != "reverse", kind="stable")
    n = len(g) // 4
    return ranked.iloc[-n:], ranked.iloc[:n]


def deltas(high, low):
    if min(len(high), len(low)) < 5:
        return
    left, right, mass = overlap_weights(high.depth, low.depth)
    for limit in (1, 2):
        paired = {}
        for gene in TARGETS:
            x = high[gene].ge(limit).to_numpy(float)
            y = low[gene].ge(limit).to_numpy(float)
            unadjusted = x.mean() - y.mean()
            yield gene, limit, "raw", unadjusted
            if mass >= 5:
                yield gene, limit, "common_raw", unadjusted
                paired[gene] = left @ x - right @ y
                yield gene, limit, "depth", paired[gene]
        if mass >= 5:
            yield "LRRC15_minus_FAP", limit, "depth", paired["LRRC15"] - paired["FAP"]


def observations(obs, graph, roots):
    for order, frame in [("coverage", obs), ("study_out_score", obs)] + [(a, graph) for a in AXES]:
        for patient, all_cells in frame.groupby("patient_id", observed=True, sort=True):
            g = all_cells if order == "coverage" else all_cells.dropna(subset=[order])
            if len(g) < 20 or patient == roots.get(order):
                continue
            base = (patient, g.batch.iat[0], order)
            yield *base, "both", 0, "eligible", 1.
            if order == "coverage":
                for gene in TARGETS:
                    for limit in (1, 2):
                        detected = g[gene].ge(limit)
                        yield *base, gene, limit, "fraction", detected.mean()
                        yield *base, gene, limit, "covered", float(detected.sum() >= 3 and detected.mean() >= .05)
            else:
                for row in deltas(*split(g, order)):
                    yield *base, *row


def summarize(d):
    rng = np.random.default_rng(SEED)
    populations = [("all", d)] + [(s, d[d.batch == s]) for s in sorted(STUDIES)] + [
        ("omit_" + s, d[d.batch != s]) for s in sorted(STUDIES)]
    keys = ["order", "target", "umi", "method"]
    require(not d.duplicated(["patient", *keys]).any() and np.isfinite(d.value).all(),
            "Duplicate patient contribution or invalid measurement")
    for study, frame in populations:
        eligible = frame[frame.method == "eligible"].groupby("order").size()
        for k, v in frame[frame.method != "eligible"].groupby(keys, sort=True):
            x = v.value.to_numpy().round(12)
            lo, hi = np.nan, np.nan
            if study == "all" and len(x) >= 5 and k[3] != "covered":
                med = np.median(rng.choice(x, (DRAWS, len(x))), axis=1)
                lo, hi = np.quantile(med, [.025, .975])
            yield dict(study=study, **dict(zip(keys, k)), eligible=eligible[k[0]], n=len(x),
                       positive=(x > 0).sum(), ties=(x == 0).sum(), negative=(x < 0).sum(),
                       median=np.median(x), lower=lo, upper=hi)


def main():
    obs, graph, roots, diag = inputs()
    d = pd.DataFrame(observations(obs, graph, roots), columns=[
        "patient", "batch", "order", "target", "umi", "method", "value"])
    audit = {"cells": len(obs), "patients": obs.patient_id.nunique(), "studies": sorted(STUDIES),
             "genes": TARGETS, "graph_cells": len(graph), "connected": int(graph.pseudotime.count()),
             "reverse_check": diag["checks"]["reverse"], "seed": SEED, "draws": DRAWS,
             "eligible": d[d.method == "eligible"].groupby("order").size().to_dict()}
    require(audit["eligible"]["coverage"] == 76, "Eligible roster changed")
    t = pd.DataFrame(summarize(d))
    OUT.mkdir(exist_ok=True, parents=True)
    t.to_csv(OUT / "atlas.tsv", sep="\t", index=False, float_format="%.12g")
    (OUT / "atlas.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(audit)


if __name__ == "__main__":
    main()
