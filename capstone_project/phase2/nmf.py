"""Assess stability of a donor-balanced CAF factor without outcome or validation data."""

from dataclasses import dataclass
import hashlib
import json
from math import ceil
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from audit.atlas import CAF, patient_key, require
from phase2.input import OUT


STUDIES = {"bassez_2021", "gao_2021", "liu_2023", "pal_2021", "tietscher_2023", "wang_2024"}
WITHOUT_WANG = STUDIES - {"wang_2024"}
STRUCTURAL = {"COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL5A2"}
REMODELING = {"COL11A1", "CTHRC1", "POSTN", "THBS2", "MMP11", "COL10A1", "INHBA", "COMP"}
ANCHORS = STRUCTURAL | REMODELING
RESERVED = {"FAP", "LRRC15"}
EXCLUDE = RESERVED | {"HBA1", "HBA2", "HBB", "HBD", "HBG1", "HBG2"}
CAP, MAX_GENES, MAX_ITER = 48, 600, 600
IDS = ["batch", "patient_id", "donor_id", "author_cell_type", "raw_row", "supported_caf"]


def normalize(raw, symbols):
    """Consume this integer CSR matrix. Keep the axes but erase reserved counts."""
    require(sparse.isspmatrix_csr(raw) and raw.has_canonical_format
            and raw.shape[1] == len(symbols) and symbols.is_unique, "Ambiguous input matrix")
    require(np.issubdtype(raw.dtype, np.integer) and raw.data.min(initial=0) >= 0,
            "Expected nonnegative raw counts")
    retain = ~symbols.isin(RESERVED)
    # Bound temporary arrays even for the full discovery cohort.
    for i in range(0, raw.nnz, 1_000_000):
        sl = slice(i, i + 1_000_000)
        raw.data[sl] *= retain[raw.indices[sl]]
    raw.eliminate_zeros()
    total = np.asarray(raw.sum(axis=1, dtype=np.float64)).ravel()
    require((total > 0).all(), "Empty library after reserved genes were removed")
    raw.data = raw.data.astype(np.float32)
    for i in range(0, raw.shape[0], 512):
        j = min(raw.shape[0], i + 512)
        block = raw.data[raw.indptr[i]:raw.indptr[j]]
        block[:] = np.log1p(block * np.repeat(10000 / total[i:j], np.diff(raw.indptr[i:j+1])))
    return raw


def read_subset(name, primary):
    data = ad.read_h5ad(OUT / f"{name}.h5ad")
    obs = data.obs[IDS].copy()
    var = data.var[["hgnc_id"]].copy()
    require(obs.index.name == "atlas_id" and obs.index.is_unique and obs.raw_row.is_unique
            and not obs.isna().any().any() and obs.supported_caf.dtype == bool,
            "Invalid cell keys or flags")
    require(obs.batch.isin(STUDIES).all() and all(patient_key(b, d) == p for b, d, p
            in zip(obs.batch, obs.donor_id, obs.patient_id)), "Unapproved study or patient key")
    require(data.obs.selected_caf.eq(primary).all() and not data.obs.ambiguous_specimen.any()
            and obs.author_cell_type.isin(CAF if primary else {"Myofibroblast"}).all(),
            "Unexpected cell source")
    require(var.hgnc_id.is_unique and not var.hgnc_id.isna().any()
            and (ANCHORS | RESERVED).issubset(var.index), "Missing or ambiguous gene")
    return normalize(data.X, var.index), obs, var


def rng_for(seed, name):
    # Unlike hash(), this is stable across processes and independent of other patients.
    digest = hashlib.sha256(f"{seed}|{name}".encode("utf8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def draw(obs, *, minimum=20, seed=41, omit="", resample=False, supported=False):
    subset = obs.loc[obs.supported_caf] if supported else obs
    sizes = subset.groupby(["batch", "patient_id"], observed=True, sort=True).size()
    roster = sizes[sizes >= minimum].rename("available").reset_index()
    roster = roster[roster.batch != omit].sort_values(["batch", "patient_id"]).copy()
    if resample:
        take = []
        for study, part in roster.groupby("batch", observed=True, sort=True):
            ids = part.patient_id.astype(str).sort_values().to_numpy()
            take.extend(rng_for(seed, study).choice(ids, ceil(0.8 * len(ids)), replace=False))
        roster = roster[roster.patient_id.isin(take)].copy()
    require(roster.patient_id.is_unique and roster.batch.nunique() >= 3, "Insufficient studies")
    roster["sampled"] = np.minimum(roster.available, CAP)
    roster["row_scale"] = np.sqrt(CAP / roster.sampled)
    by_person = subset.groupby("patient_id", observed=True).groups
    rows = []
    for patient, n in zip(roster.patient_id, roster.sampled):
        cells = by_person[patient].sort_values()
        selected = rng_for(seed, patient).choice(len(cells), int(n), replace=False)
        rows.append(obs.index.get_indexer(cells[np.sort(selected)]))
    return roster.reset_index(drop=True), rows


def training_matrix(x, symbols, roster, rows):
    """Use only sampled rows to estimate prevalence, variance and features."""
    studies = {}
    support = np.zeros(len(symbols), dtype=int)
    variance = np.zeros(len(symbols))
    for batch, idx in zip(roster.batch, rows, strict=True):
        block = x[idx].astype(np.float64)
        n = len(idx)
        detected = np.bincount(block.indices, minlength=x.shape[1]) >= ceil(n / 10)
        support += detected
        if batch not in studies:
            studies[batch] = np.zeros(len(symbols), dtype=bool)
        studies[batch] |= detected
        mean = np.bincount(block.indices, block.data, minlength=x.shape[1]) / n
        second = np.bincount(block.indices, block.data**2, minlength=x.shape[1]) / n
        variance += (second - mean**2) / len(rows)
    use = (~symbols.isin(EXCLUDE) & ~symbols.str.startswith(("MT-", "RPL", "RPS"))
           & (support >= max(3, ceil(len(rows) / 5))) & (sum(studies.values()) >= 3))
    idx = np.flatnonzero(use)
    cols = idx[np.lexsort((symbols.to_numpy()[idx], -variance[idx]))[:MAX_GENES]]
    require(len(cols) >= 20, "Fewer than 20 supported genes")
    matrix = x[np.concatenate(rows)][:, cols].toarray().astype(np.float64)
    matrix *= np.repeat(roster.row_scale.to_numpy(), roster.sampled.to_numpy())[:, None]
    return matrix, cols, int(use.sum())


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def factor_profile(raw, symbols):
    """Choose solely by alignment with the anchor vector, never by refit similarity."""
    norms = np.linalg.norm(raw, axis=1)
    unit = divide(raw, norms[:, None])
    specific = divide(unit**2, unit.sum(axis=0))
    score = divide(specific @ symbols.isin(ANCHORS),
                   np.linalg.norm(specific, axis=1) * np.sqrt(len(ANCHORS)))
    chosen = int(np.argmax(score))
    values = specific[chosen]
    ranked = np.lexsort((symbols.to_numpy(), -values))
    top = ranked[values[ranked] > 0][:20]
    groups = ["structural" if g in STRUCTURAL else "remodeling" if g in REMODELING
              else "other" for g in symbols[top]]
    panel = pd.DataFrame({"symbol": symbols[top], "weight": divide(values[top], values[top].sum()),
                          "rank": np.arange(1, len(top)+1), "anchor_group": groups})
    return chosen, score, unit, specific, panel


@dataclass
class Fit:
    info: dict
    roster: pd.DataFrame
    rows: np.ndarray
    model: NMF
    cols: np.ndarray
    selected: np.ndarray
    panel: pd.DataFrame
    loadings: pd.DataFrame

    def score(self, x, symbols):
        idx = symbols.get_indexer(self.panel.symbol)
        require(len(idx) == 20 and (idx >= 0).all(), "Incomplete panel")
        return x[:, idx] @ self.panel.weight.to_numpy()


def fit(x, obs, symbols, kind="primary", reference=None, *, rank=4, seed=41,
        minimum=20, omit="", resample=False, supported=False):
    sampling_seed = 41 if kind == "restart" else seed
    roster, rows = draw(obs, minimum=minimum, seed=sampling_seed, omit=omit,
                        resample=resample, supported=supported)
    matrix, cols, n_supported = training_matrix(x, symbols, roster, rows)
    model = NMF(n_components=rank, init="random", solver="cd", tol=1e-4, max_iter=MAX_ITER,
                random_state=seed, beta_loss="frobenius", alpha_W=0, alpha_H=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit_transform(matrix)
    warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    chosen, scores, unit, specific, panel = factor_profile(model.components_, symbols[cols])
    selected = np.zeros(len(symbols))
    selected[cols] = specific[chosen]
    hits = len(set(panel.symbol) & ANCHORS)
    remodeling = len(set(panel.symbol) & REMODELING)
    biological = len(panel) == 20 and hits >= 3 and remodeling >= 1
    n_empty = int(np.sum(unit.sum(axis=1) == 0))
    converged = model.n_iter_ < MAX_ITER and not warned and n_empty == 0
    if reference is None:
        cosine, shared, jaccard = 1., len(panel), 1.
    else:
        cosine = float(divide(selected @ reference.selected,
                              np.linalg.norm(selected) * np.linalg.norm(reference.selected)))
        shared = len(set(panel.symbol) & set(reference.panel.symbol))
        jaccard = shared / max(1, len(set(panel.symbol) | set(reference.panel.symbol)))
    label = f"{kind}_{rank}_{seed}" + (f"_{omit}" if omit else "")
    info = dict(fit=label, kind=kind, held_out_study=omit, seed=seed, sampling_seed=sampling_seed,
                rank=rank, minimum=minimum, train_patients=len(roster), n_cells=len(matrix),
                train_studies=int(roster.batch.nunique()), supported_genes=n_supported,
                features=len(cols), iterations=int(model.n_iter_), warning=warned,
                empty_components=n_empty, converged=bool(converged),
                relative_error=float(model.reconstruction_err_ / np.linalg.norm(matrix)),
                component=chosen + 1, anchor_cosine=float(scores[chosen]), anchor_hits=hits,
                remodeling_hits=remodeling, biological=biological, cosine=cosine,
                shared=shared, jaccard=jaccard,
                passed=bool(converged and biological and cosine >= 0.65 and jaccard >= 0.25))
    loadings = pd.DataFrame({"symbol": symbols[cols], "component": chosen + 1,
                             "specificity_adjusted": specific[chosen]})
    for i in range(rank):
        loadings[f"loading_{i+1}"] = model.components_[i]
        loadings[f"unit_{i+1}"] = unit[i]
    print(label, len(roster), model.n_iter_, hits, round(cosine, 3), shared, info["passed"],
          flush=True)
    return Fit(info, roster, np.concatenate(rows), model, cols, selected, panel, loadings)


def decision(stability, studies):
    require(studies == STUDIES or studies == WITHOUT_WANG, "Unexpected study roster")
    out = {}
    for kind, n, minimum in [("primary", 1, 1), ("restart", 2, 1), ("rank", 2, 1),
                              ("subsample", 10, 8), ("study", len(studies), ceil(.8 * len(studies)))]:
        part = stability[stability.kind == kind]
        require(len(part) == n and part.fit.is_unique, f"Incomplete group {kind}")
        passed = int(part.passed.sum())
        qualifies = passed >= minimum
        if kind == "study":
            require(set(part.held_out_study) == studies, "Missing study refit")
            qualifies &= {"bassez_2021", "pal_2021"}.issubset(part.loc[part.passed, "held_out_study"])
        out[kind] = dict(passed=passed, attempted=n, minimum=minimum, qualifies=qualifies)
    return out, all(item["qualifies"] for item in out.values())


def project(x, main):
    """Re-estimate unweighted cell coefficients with fixed primary gene loadings."""
    model = main.model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        w = model.transform(x[:, main.cols].astype(np.float64))
    w *= np.linalg.norm(model.components_, axis=1)[None, :]
    den = w.sum(axis=1)
    usage = divide(w[:, main.info["component"] - 1], den)
    usage[den == 0] = np.nan
    return usage, {"warning": any(issubclass(t.category, ConvergenceWarning) for t in caught),
                   "zero_mass": int((den == 0).sum())}


def aggregate(obs, x, symbols, main, omissions):
    cells = obs.copy()
    cells["eligible_for_fit"] = cells.patient_id.isin(main.roster.patient_id)
    cells["sampled_primary"] = np.isin(np.arange(len(obs)), main.rows)
    cells["nmf_score"] = main.score(x, symbols)
    cells["marker_score"] = np.asarray(
        x[:, symbols.get_indexer(sorted(ANCHORS))].sum(axis=1, dtype=np.float64)
    ).ravel() / len(ANCHORS)
    cells["usage"], projection = project(x, main)
    cells["study_out_score"] = np.nan
    for refit in omissions:
        idx = cells.batch == refit.info["held_out_study"]
        require(not cells.loc[idx, "patient_id"].isin(refit.roster.patient_id).any(),
                "Study leakage")
        cells.loc[idx, "study_out_score"] = refit.score(x[idx.to_numpy()], symbols)
    require(cells.study_out_score.notna().all(), "Incomplete study omissions")
    patients = cells.groupby(["batch", "patient_id"], observed=True, sort=True).agg(
        n_cells=("raw_row", "size"), n_specimens=("donor_id", "nunique"),
        eligible_for_fit=("eligible_for_fit", "first"), sampled_primary=("sampled_primary", "sum"),
        nmf_score=("nmf_score", "mean"), marker_score=("marker_score", "mean"),
        usage=("usage", "mean"), study_out_score=("study_out_score", "mean")
    ).reset_index()
    eligible = patients.loc[patients.eligible_for_fit]
    require(patients.patient_id.is_unique and int(patients.n_cells.sum()) == len(obs)
            and len(eligible) == main.info["train_patients"]
            and int(patients.sampled_primary.sum()) == main.info["n_cells"],
            "Patient denominator mismatch")
    studies = []
    for study, group in eligible.groupby("batch", observed=True, sort=True):
        studies.append(dict(batch=study, n_patients=len(group),
            n_cells=int(group.n_cells.sum()), n_sampled=int(group.sampled_primary.sum()),
            spearman=(group.nmf_score.corr(group.study_out_score, method="spearman")
                      if len(group) >= 3 else None)))
    return cells, patients, projection, pd.DataFrame(studies)


def save(df, suffix):
    gz = {"method": "gzip", "mtime": 0} if suffix.endswith(".gz") else None
    df.to_csv(OUT / f"nmf_{suffix}", sep="\t", index=False, compression=gz, lineterminator="\n")


def run():
    with threadpool_limits(limits=1):
        _run()


def _run():
    x, obs, var = read_subset("cafs", True)
    symbols = var.index
    studies_present = set(obs.batch)
    require(studies_present == STUDIES or studies_present == WITHOUT_WANG,
            "Unexpected study roster")
    main = fit(x, obs, symbols)
    require(set(main.roster.batch) == studies_present, "Revisit study omission denominators")
    refits = [main]
    for seed in [73, 109]:
        refits.append(fit(x, obs, symbols, "restart", main, seed=seed))
    for rank in [3, 5]:
        refits.append(fit(x, obs, symbols, "rank", main, rank=rank))
    for seed in range(201, 211):
        refits.append(fit(x, obs, symbols, "subsample", main, seed=seed, resample=True))
    omissions = [fit(x, obs, symbols, "study", main, omit=name) for name in sorted(studies_present)]
    refits.extend(omissions)
    refits.append(fit(x, obs, symbols, "minimum50", main, minimum=50))
    refits.append(fit(x, obs, symbols, "supported", main, supported=True))
    extra_x, extra_obs, extra_var = read_subset("myofibroblasts", False)
    require(set(extra_obs.batch).issubset(studies_present)
            and var.equals(extra_var) and not extra_obs.index.isin(obs.index).any()
            and not extra_obs.raw_row.isin(obs.raw_row).any(), "Invalid sensitivity cohort")
    expanded = sparse.vstack([x, extra_x], format="csr")
    refits.append(fit(expanded, pd.concat([obs, extra_obs]), symbols, "expanded", main))
    del expanded

    stability = pd.DataFrame([f.info for f in refits])
    groups, promote = decision(stability, studies_present)
    save(stability, "stability.tsv")
    save(main.panel, "weights.tsv")
    save(main.loadings, "loadings.tsv")
    save(pd.concat([f.panel.assign(fit=f.info["fit"]) for f in refits]), "panels.tsv")
    save(pd.concat([f.roster.assign(fit=f.info["fit"]) for f in refits]), "training.tsv")
    cells, patients, projection, studies = aggregate(obs, x, symbols, main, omissions)
    save(cells.reset_index(), "cells.tsv.gz")
    save(patients, "patients.tsv")
    save(studies, "studies.tsv")
    selected = patients[patients.eligible_for_fit]
    result = {
        "promote": promote, "groups": groups, "primary": main.info,
        "sensitivity": [f.info for f in refits[-3:]],
        "primary_cells": len(obs), "primary_patients": len(patients),
        "eligible_cells": int(selected.n_cells.sum()), "eligible_patients": len(selected),
        "extra_myofibroblasts": len(extra_obs), "projection": projection,
        "study_out_spearman_eligible": selected.nmf_score.corr(selected.study_out_score,
                                                               method="spearman"),
        "study_out_spearman_all": patients.nmf_score.corr(patients.study_out_score,
                                                          method="spearman"),
        "marker_spearman_eligible": selected.nmf_score.corr(selected.marker_score,
                                                            method="spearman"),
        "usage_spearman_eligible": selected.nmf_score.corr(selected.usage, method="spearman"),
        "structural": sorted(STRUCTURAL), "remodeling": sorted(REMODELING),
        "reserved": sorted(RESERVED),
    }
    (OUT / "nmf.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                   encoding="utf8")
    print("Passes required discovery checks:", promote, flush=True)


if __name__ == "__main__":
    run()
