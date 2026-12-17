"""Independent global and within-lineage discovery. Run python -m phase7.nmf.

Use the five corrected Phase 2 discovery studies and shared broad lineage
definitions only. No response data, prior marker rankings, paired assays or
clinical feature availability enter this analysis. The rank budgets (7 global,
3 local) define working resolutions. Adjacent fits test sensitivity. A panel
is descriptive even when it survives these perturbations.
"""
import argparse
import hashlib
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from joblib import Parallel, delayed, parallel_config
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from audit.atlas import patient_key, require
from phase2.select import ID_COLUMNS, FLAG_COLUMNS, OUT as SOURCE, align, iter_csr
from phase4d.atlas import CLASSES, STUDIES, lineage

OUT = Path("work/phase7")
HELD = set("FAP LRRC15 ESR1 PGR ERBB2 AURKA BIRC5 CCNB1 MKI67 MYBL2 CD3D CD79A LST1 MS4A1 PTPRC TYROBP".split())
DROP = set("HBA1 HBA2 HBB HBD HBG1 HBG2".split())
STARTS = (41, 73, 127)
MAX_ITER = 700


def sample(q):
    """Sample once by hashed donor-lineage stratum. Global uses a nested prefix."""
    position = np.zeros(len(q), dtype=int)
    for key, idx in q.groupby(["patient_id", "lineage"], observed=True).indices.items():
        if len(idx) < 20 or key[1] not in CLASSES:
            continue
        seed = int.from_bytes(hashlib.sha256(f"7|{key[0]}|{key[1]}".encode()).digest()[:8], "little")
        order = idx[np.argsort(q.index[idx], kind="stable")]
        rows = np.random.default_rng(seed).permutation(order)[:32]
        position[rows] = np.arange(1, len(rows)+1)
    return position


def prepare():
    q = pd.read_csv(SOURCE/"qc.tsv.gz", sep="\t", usecols=["atlas_id", *ID_COLUMNS, *FLAG_COLUMNS],
                    index_col="atlas_id", keep_default_na=False)
    with h5py.File(SOURCE/"discovery.h5ad", "r") as h:
        obs, var = read_elem(h["obs"]), read_elem(h["var"])
        q = align(obs, q)
        q = q.loc[q.qc_pass & q.batch.isin(STUDIES)].copy()
        require(len(q) == 402445 and q.selected_caf.sum() == 28452 and not q.ambiguous_specimen.any()
                and set(q.batch) == STUDIES and var.index.is_unique and var.hgnc_id.is_unique
                and not var.hgnc_id.isna().any() and HELD.issubset(var.index), "Discovery axes changed")
        keys = q[["patient_id", "batch", "donor_id"]].drop_duplicates()
        require(keys.patient_id.nunique() == 81 and all(patient_key(b, d) == p for p, b, d in
                keys.itertuples(index=False, name=None)), "Unexpected donor identity")
        q["lineage"] = q.author_cell_type.map({k: lineage(k) for k in q.author_cell_type.unique()})
        q.loc[q.selected_caf, "lineage"] = "caf"
        q["draw"] = sample(q)
        chosen = q.loc[q.draw.gt(0), ["batch", "patient_id", "author_cell_type", "lineage", "draw"]]
        used = obs.index.isin(chosen.index)
        require(obs.index[used].equals(chosen.index), "Sample axis mismatch")
        chunks = [x[used[i:j]] for i, j, x in iter_csr(h["X"]) if used[i:j].any()]
        raw = sparse.vstack(chunks, format="csr")
        require(raw.has_canonical_format and raw.data.min() > 0 and raw.shape == (len(chosen), len(var))
                and np.issubdtype(raw.dtype, np.integer), "Unrecognized count data")
    # Eliminate reserved markers from normalization, feature selection and fitting.
    raw = raw[:, ~var.index.isin(HELD)]
    genes = var.index[~var.index.isin(HELD)]
    depth = np.asarray(raw.sum(axis=1)).ravel()
    require(np.all(depth > 0), "Zero depth")
    chosen = chosen.copy()
    chosen["depth"] = depth
    raw.data = np.log1p(raw.data * np.repeat(10000/depth, np.diff(raw.indptr))).astype(np.float32)
    keep = ~genes.isin(DROP) & ~genes.str.startswith(("MT-", "RPL", "RPS", "MRPL", "MRPS"))
    return chosen.reset_index(drop=True), raw[:, keep], genes[keep]


def weights(obs):
    """Equal lineage mass, sqrt(number of eligible donors) per study within
    lineage, equal donors within each study and equal cells within each stratum.
    """
    size = obs.groupby(["lineage", "patient_id"], observed=True).patient_id.transform("size")
    donors = obs.groupby(["lineage", "batch"], observed=True).patient_id.transform("nunique")
    mass = 1 / (size * np.sqrt(donors))
    mass /= mass.groupby(obs.lineage, observed=True).transform("sum")
    return (mass / mass.mean()).to_numpy()


def matrix(obs, x, genes, scope, omit):
    """Recompute variance, support and normalization weights on retained donors."""
    local = obs.draw.le(16) if scope == "global" else obs.lineage.eq(scope)
    sel = local & obs.batch.ne(omit)
    z = obs.loc[sel].reset_index(drop=True)
    a = x[sel.to_numpy()].astype(np.float64)
    w = weights(z)
    ids, labels = pd.factorize(z.patient_id)
    pool = sparse.csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))), shape=(len(labels), len(ids)))
    support = pool @ (a > 0)
    support.data[:] = 1
    donors = z.drop_duplicates("patient_id").batch
    study = pd.get_dummies(donors, dtype=float).to_numpy().T @ support
    eligible = (np.asarray(support.sum(0)).ravel() >= max(3, int(np.ceil(len(labels)*.10)))) & (
        (study > 0).sum(0) >= 2)
    mu = a.T @ w / len(w)
    var = (a.power(2).T @ w) / len(w) - mu**2
    ix = np.flatnonzero(eligible & (var > 0))
    cols = ix[np.lexsort((genes.to_numpy()[ix], -var[ix]))[:600]]
    require(len(cols) >= 100 and not HELD.intersection(genes[cols]), "Insufficient independent HVGs")
    scale = np.sqrt(w)
    a = a[:, cols].toarray(order="C")
    a *= scale[:, None]
    return a, genes[cols], z, scale


def profiles(h, genes):
    """Unique dominant factor within a fit. Equal length is a fixed budget."""
    norms = np.linalg.norm(h, axis=1)
    require((norms > 0).all() and (h >= 0).all(), "Degenerate loading")
    units = h / norms[:, None]
    spec = units**2 / np.maximum(units.sum(axis=0), 1e-30)
    panels = []
    for k, values in enumerate(spec):
        ix = np.flatnonzero((units.argmax(axis=0) == k) & (values > 0))
        top = ix[np.lexsort((genes.to_numpy()[ix], -values[ix]))[:10]]
        require(len(top) == 10, "Factor has fewer than ten specific genes")
        panels.append(genes[top].tolist())
    return pd.DataFrame(units.T, index=genes), pd.DataFrame(spec.T, index=genes), panels


def fit(a, genes, scale, k, seed):
    model = NMF(n_components=k, init="random", solver="cd", max_iter=MAX_ITER, tol=1e-4,
                random_state=seed, beta_loss="frobenius")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        w = model.fit_transform(a)
    units, spec, panels = profiles(model.components_, genes)
    activation = w * np.linalg.norm(model.components_, axis=1) / scale[:, None]
    converged = model.n_iter_ < MAX_ITER and not any(issubclass(m.category, ConvergenceWarning) for m in caught)
    return dict(components=units, spec=spec, panels=panels, activation=activation,
                seed=seed, iterations=model.n_iter_, relative_error=float(model.reconstruction_err_/np.linalg.norm(a)),
                converged=converged)

def matching(a, b):
    """One-to-one match on the union of HVGs. Lower rank leaves one unmatched."""
    left, right = a.align(b, axis=0, join="outer", fill_value=0.)
    u, v = left.to_numpy(), right.to_numpy()
    sim = (u / np.linalg.norm(u, axis=0)).T @ (v / np.linalg.norm(v, axis=0))
    i, j = linear_sum_assignment(sim, maximize=True)
    return {int(k): (int(l), float(sim[k, l])) for k, l in zip(i, j, strict=True)}


def diagnostics(z, activation):
    d = z.assign(value=activation)
    means = d.groupby(["batch", "patient_id"], observed=True)[["value", "depth"]].mean().reset_index()
    s = means.groupby("batch", observed=True).value.transform("mean")
    eta = np.var(s) / np.var(means.value)
    depth = spearmanr(means.depth, means.value).statistic
    # Descriptive, unadjusted variance share associated with published fine
    # annotations after removing each donor-by-lineage mean. Labels use RNA.
    strata = ["patient_id", "lineage"]
    center = d.groupby(strata, observed=True).value.transform("mean")
    fitted = d.groupby([*strata, "author_cell_type"], observed=True).value.transform("mean")
    subtype = np.sum((fitted-center)**2) / np.sum((d.value-center)**2)
    lin = d.groupby("lineage", observed=True).value.mean()
    require(np.isfinite([eta, depth, subtype]).all(), "Undefined diagnostic")
    return dict(study_eta2=eta, depth_rho=depth, subtype_eta2=subtype, peak_lineage=lin.idxmax())


def run_scope(obs, x, genes, scope):
    k = 7 if scope == "global" else 3
    a, symbols, z, scale = matrix(obs, x, genes, scope, "")
    candidates = [fit(a, symbols, scale, k, seed) for seed in STARTS]
    primary = min(candidates, key=lambda r: (not r["converged"], r["relative_error"], r["seed"]))
    names = [f"nmf_{scope}_{i+1}" for i in range(k)]
    scores = primary["components"].set_axis(names, axis=1).rename_axis("gene").reset_index()
    panel = [dict(panel=name, gene=g, rank=j+1) for name, selected in zip(names, primary["panels"], strict=True)
             for j, g in enumerate(selected)]
    rows = []

    def compare(alt, kind, omit=""):
        pairs = matching(primary["spec"], alt["spec"])
        for i, name in enumerate(names):
            j, cosine = pairs.get(i, (-1, 0.))
            first, second = primary["panels"][i], alt["panels"][j] if j >= 0 else []
            shared = len(set(first) & set(second))
            shared5 = len(set(first[:5]) & set(second[:5]))
            rows.append(dict(panel=name, kind=kind, omitted=omit, seed=alt["seed"],
                             components=len(alt["panels"]), iterations=alt["iterations"],
                             relative_error=alt["relative_error"], converged=alt["converged"],
                             partner=j+1, cosine=cosine, shared=shared, shared5=shared5,
                             supported=bool(primary["converged"] and alt["converged"]
                                            and cosine >= .70 and shared >= 5)))
    for alt in candidates:
        compare(alt, "reference" if alt is primary else "restart")
    for delta, kind in ((-1, "rank_low"), (1, "rank_high")):
        compare(fit(a, symbols, scale, k+delta, primary["seed"]), kind)
    del a
    for study in sorted(z.batch.unique()):
        b, labels, _, wt = matrix(obs, x, genes, scope, study)
        compare(fit(b, labels, wt, k, primary["seed"]), "omit", study)
        del b
    quality = []
    for i, name in enumerate(names):
        checks = pd.DataFrame([r for r in rows if r["panel"] == name])
        omitted = checks.loc[checks.kind == "omit"]
        require(len(omitted) == z.batch.nunique() >= 3, "Missing omission")
        quality.append(dict(panel=name, scope=scope, cells=len(z), donors=z.patient_id.nunique(),
                            studies=z.batch.nunique(), converged=primary["converged"],
                            omit_min_cosine=omitted.cosine.min(), omit_median_cosine=omitted.cosine.median(),
                            omit_median_shared=omitted.shared.median(), omit_median_shared5=omitted.shared5.median(),
                            omit_supported=omitted.supported.sum(), omit_count=len(omitted),
                            restart_min_cosine=checks.loc[checks.kind == "restart", "cosine"].min(),
                            rank_low_cosine=checks.loc[checks.kind == "rank_low", "cosine"].iat[0],
                            rank_high_cosine=checks.loc[checks.kind == "rank_high", "cosine"].iat[0],
                            **diagnostics(z, primary["activation"][:, i])))
    print(f"{scope} {len(z)} cells, {z.patient_id.nunique()} donors, converged {primary['converged']}", flush=True)
    return panel, rows, quality, scores


def worker(*args):
    with threadpool_limits(limits=1):
        return run_scope(*args)


def run_parallel(tasks, jobs):
    # Joblib's memory-mapped filenames can exceed the Windows path limit
    # inside a course repository. Send the sampled matrix to each worker
    # directly. Reduce --jobs if memory is limited.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=jobs, max_nbytes=None)(tasks)


def main(jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    obs, x, genes = prepare()
    print("Sampled", len(obs), "cells. Fitting NMF.", flush=True)
    tasks = (delayed(worker)(obs, x, genes, scope) for scope in ("global", *CLASSES))
    results = run_parallel(tasks, jobs)
    files = {name: pd.DataFrame([r for result in results for r in result[i]])
             for i, name in enumerate(["nmf", "nmf_refits", "nmf_quality"])}
    files["global_scores"] = results[0][3]
    require(len(files["nmf"]) == 280 and files["nmf"].panel.nunique() == 28
            and HELD.isdisjoint(files["nmf"].gene), "Panel output mismatch")
    for name, df in files.items():
        df.to_csv(OUT / f"{name}.tsv", sep="\t", index=False, float_format="%.15g", lineterminator="\n")
    print("Wrote", sorted(files), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 10), default=8)
    main(parser.parse_args().jobs)
