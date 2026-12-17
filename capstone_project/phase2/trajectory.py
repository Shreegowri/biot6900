"""Rebuild and stress-test a discovery-only diffusion graph from filtered CAF counts."""
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

WORK = Path("work/phase2")
STUDIES = {"bassez_2021", "gao_2021", "liu_2023", "pal_2021", "tietscher_2023", "wang_2024"}
MATRIX = ["MMP11", "CTHRC1", "ASPN"]
RESIDENT = ["DPP4", "APOD", "PDK4"]
ROOTS = {"pseudotime": "CD34", "alternate": "CFD", "reverse": "POSTN"}
HELD = MATRIX + RESIDENT + list(ROOTS.values())
EXCLUDE = HELD + ["LRRC15", "FAP", "PI16", "COL11A1"]
SEED, CAP, K, MODES = 7241, 120, 25, 15


def require(condition, why):
    if not condition:
        raise ValueError(why)


def balance(obs, cap=CAP):
    """Sampling depends only on the cell and person keys."""
    require(obs.index.is_unique and not obs.patient_id.isna().any(), "Invalid cell or patient IDs")
    require(obs.groupby("patient_id", observed=True).batch.nunique().eq(1).all(),
            "A patient spans multiple studies")
    hashes = [hashlib.sha256(f"{SEED}|{key}".encode()).digest() for key in obs.index]
    order = obs.assign(_hash=hashes).sort_values("_hash")
    return order.groupby("patient_id", observed=True).head(cap).drop(columns="_hash")


def prepare(data):
    cols = ["batch", "donor_id", "patient_id", "author_cell_type", "raw_row"]
    require(data.obs.selected_caf.eq(True).all(), "Unselected cell in CAF matrix")
    obs = data.obs[cols].copy()
    require(not obs.isna().any().any() and obs.raw_row.is_unique, "Missing IDs or reused raw row")
    obs = obs.astype({c: str for c in cols[:-1]})
    require(set(obs.batch) <= STUDIES and obs.batch.nunique() >= 3, "Unexpected study or holdout")
    require(all(p.startswith(b + "::") for b, p in zip(obs.batch, obs.patient_id)), "Patient namespace")
    require(data.var_names.is_unique and set(HELD) <= set(data.var_names), "Gene mismatch")
    selected = balance(obs)
    ix = obs.index.get_indexer(selected.index)
    x = sparse.csr_matrix(data.X[ix], dtype=np.float64)
    require(np.all(np.isfinite(x.data)) and np.all(x.data >= 0) and np.all(x.data == np.floor(x.data)),
            "Expected untransformed counts")
    keep = ~data.var_names.isin(EXCLUDE)
    graph = x[:, keep]
    depth = graph.sum(axis=1).A1
    require(np.all(depth > 0), "Empty retained library")
    selected["graph_umis"] = depth.astype(int)
    markers = x[:, data.var_names.get_indexer(HELD)].toarray()
    panels = pd.DataFrame(np.log1p(markers * (10000 / depth)[:, None]), index=selected.index, columns=HELD)
    selected["heldout_matrix"] = panels[MATRIX].mean(axis=1)
    selected["heldout_resident"] = panels[RESIDENT].mean(axis=1)
    graph = graph.multiply((10000 / depth)[:, None]).tocsr()
    graph.eliminate_zeros()
    graph.data = np.log1p(graph.data)
    symbols = data.var_names[keep]
    features = ~symbols.str.match(r"^(MT-|RP[SL][0-9]|RPLP[0-9])")
    return selected, graph[:, features], symbols[features], panels[list(ROOTS.values())], obs


def variable_genes(x, study, n=1500):
    """Equally weighted within-study dispersion percentiles, 0 if underdetected."""
    scores = np.zeros(x.shape[1])
    for b in np.unique(study):
        sub = x[study == b]
        mu = sub.mean(axis=0).A1
        variance = sub.power(2).mean(axis=0).A1 - mu ** 2
        valid = np.flatnonzero(sub.getnnz(axis=0) >= max(3, 0.02 * sub.shape[0]))
        for group in np.array_split(valid[np.argsort(mu[valid], kind="stable")], 20):
            if group.size:
                scores[group] += rankdata(variance[group] / mu[group]) / group.size
    require(np.count_nonzero(scores) >= n, "Insufficient variable genes")
    return np.argsort(-scores, kind="stable")[:n]


def knn_graph(pc, k=K):
    """Adaptive Gaussian edges and the directed neighbor list before symmetrizing."""
    distances, links = NearestNeighbors(n_neighbors=k, algorithm="brute", n_jobs=1).fit(pc).kneighbors()
    width = np.maximum(distances[:, -1], 1e-10)
    weights = np.exp(-np.square(distances) / (width[:, None] * width[links]))
    ids = np.repeat(np.arange(len(pc)), k)
    edges = sparse.csr_matrix((weights.ravel(), (ids, links.ravel())), shape=(len(pc), len(pc)))
    edges.eliminate_zeros()
    return edges.maximum(edges.T), edges.minimum(edges.T), links


def components(edges):
    count, labels = connected_components(edges, directed=False)
    size = np.bincount(labels)
    return int(count), labels, int(size.argmax())


def diffusion(edges, modes=MODES):
    """Right eigenfunctions of the density-normalized Markov operator."""
    require(len(edges.shape) == 2 and edges.shape[0] > modes + 1, "Component too small")
    q = edges.sum(axis=1).A1
    require((q > 0).all(), "Isolated row in diffusion graph")
    inv = sparse.diags(1 / q)
    affinity = inv @ edges @ inv
    degree = affinity.sum(axis=1).A1
    scale = sparse.diags(1 / np.sqrt(degree))
    op = scale @ affinity @ scale
    init = np.random.default_rng(SEED).standard_normal(len(degree))
    values, vectors = eigsh(op, k=modes + 1, which="LA", v0=init, tol=1e-9)
    require(abs(values[-1] - 1) < 1e-6 and values[-2] < 1 - 1e-10, "Nonunique stationary mode")
    eig = values[-2::-1]
    right = vectors[:, -2::-1] / np.sqrt(degree[:, None] / degree.sum())
    sign = np.sign(right[np.abs(right).argmax(axis=0), np.arange(modes)])
    return right * sign * eig / (1 - eig), eig


def anchor(coords, expression, patients, avoid=None):
    """Closest high-expressing cell to an equal-patient centroid."""
    centers, eligible = [], []
    for p in np.unique(patients):
        if p == avoid:
            continue
        ids = np.flatnonzero((patients == p) & (expression > 0))
        if ids.size:
            best = ids[np.argsort(-expression[ids], kind="stable")[:int(np.ceil(ids.size / 10))]]
            eligible.extend(best)
            centers.append(coords[best].mean(axis=0))
    require(len(centers) >= 2, "Root marker expressed in fewer than two patients")
    distance = np.linalg.norm(coords[eligible] - np.mean(centers, axis=0), axis=1)
    return eligible[int(np.argmin(distance))]


def fit(obs, x, symbols, roots, center=False):
    batch = obs.batch.to_numpy()
    features = variable_genes(x, batch)
    a = x[:, features].toarray()
    if center:
        for b in np.unique(batch):
            a[batch == b] -= a[batch == b].mean(axis=0)
    pc = PCA(n_components=25, svd_solver="randomized", random_state=SEED).fit_transform(a)
    pc /= np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-10)
    union, mutual, links = knn_graph(pc)
    count, component, largest = components(union)
    n_mutual, units, biggest = components(mutual)
    use = component == largest
    coordinates, values = diffusion(union[use][:, use])
    cells = obs.copy()
    cells["component"] = component
    cells["connected"] = use
    cells.loc[use, ["DC1", "DC2", "DC3"]] = coordinates[:, :3]
    fits = dict(sampled=len(cells), connected=int(use.sum()), components=count,
                component_sizes=sorted(np.bincount(component).tolist(), reverse=True),
                reciprocal_components=n_mutual, reciprocal_largest=int((units == biggest).sum()),
                eigenvalues=values.tolist())
    for name, key in (("study", "batch"), ("patient", "patient_id")):
        group = obs[key].to_numpy()
        cells["same_" + name] = (group[links] == group[:, None]).mean(axis=1)
        frequencies = obs[key].value_counts().astype(float).to_numpy()
        fits["same_" + name] = float(cells["same_" + name].mean())
        fits["expected_same_" + name] = float((frequencies @ (frequencies - 1)) / (len(group) * (len(group)-1)))
    patients = obs.patient_id.to_numpy()[use]
    primary = None
    for column, marker in ROOTS.items():
        i = anchor(coordinates, roots.loc[obs.index[use], marker].to_numpy(), patients, primary)
        distances = np.linalg.norm(coordinates - coordinates[i], axis=1)
        cells.loc[use, column] = distances / distances.max()
        fits[column + "_root"] = str(obs.index[use][i])
        fits[column + "_patient"] = str(patients[i])
        if primary is None:
            primary = patients[i]
    return cells, fits, symbols[features]


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def patient_table(cells, root, column="pseudotime", invert=False):
    """Each patient has one row regardless of sample or cell count."""
    rows = []
    for p, all_samples in cells.groupby("patient_id"):
        g = all_samples.dropna(subset=[column]).sort_values(column, ascending=not invert, kind="stable")
        row = dict(patient_id=p, batch=all_samples.batch.iat[0], sampled=len(all_samples),
                   connected=len(g), eligible=len(g) >= 20 and p != root, root_patient=p == root)
        if len(g) >= 20:
            q = len(g) // 4
            for panel in ("matrix", "resident"):
                marker = g["heldout_" + panel]
                row["delta_" + panel] = marker.iloc[-q:].mean() - marker.iloc[:q].mean()
            row["delta_balance"] = row["delta_matrix"] - row["delta_resident"]
            row["depth_rho"] = rho(g[column].to_numpy(), g.graph_umis.to_numpy()) * (-1 if invert else 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("patient_id")


def changes(patients):
    eligible = patients[patients.eligible]
    summary = dict(eligible=len(eligible))
    if len(eligible):
        for col in ("delta_matrix", "delta_resident", "delta_balance", "depth_rho"):
            summary[col] = float(eligible[col].median())
        summary["positive"] = int((eligible.delta_balance > 0).sum())
        summary["fraction_positive"] = summary["positive"] / len(eligible)
    return summary


def compare(base, refit, primary, other, column="pseudotime"):
    """Rank agreement uses only retained cells and never the two root patients."""
    reverse = column == "reverse"
    current = refit[column] * (-1 if reverse else 1)
    both = base[["batch", "patient_id", "pseudotime"]].join(
        current.rename("other"), how="inner", validate="one_to_one").dropna()
    shared = len(both)
    both = both[~both.patient_id.isin([primary, other])]
    rows = []
    for p, group in both.groupby("patient_id"):
        if len(group) >= 20:
            rows.append(dict(patient_id=p, batch=group.batch.iat[0], cells=len(group),
                             rho=rho(group.pseudotime.to_numpy(), group.other.to_numpy())))
    detail = pd.DataFrame(rows, columns=["patient_id", "batch", "cells", "rho"])
    valid = detail.rho.dropna()
    return (dict(shared=shared, patients=len(valid), median_rho=float(valid.median()) if len(valid) else None),
            detail)


def classify(primary, comparisons):
    """These rules are fixed before the first fit. Missing comparisons fail."""
    checks = {"connectivity": primary["connected"] / primary["sampled"] >= 0.90,
              "patient_support": primary["eligible"] >= 20,
              "heldout_direction": primary.get("fraction_positive", 0) >= 0.60}
    for row in comparisons:
        key = row["comparison"]
        if key == "study_centered":
            continue
        minimum = {"alternate": 0.70, "reverse": 0.50}.get(key, 0.60)
        score = row["median_rho"]
        checks[key] = score is not None and score >= minimum
    return checks


def export(table, name, index=False):
    table.to_csv(WORK / f"trajectory_{name}.tsv", sep="\t", index=index,
                 float_format="%.9g", lineterminator="\n")


def run():
    data = ad.read_h5ad(WORK / "cafs.h5ad")
    obs, x, symbols, roots, total = prepare(data)
    del data
    print(f"Graph input {len(obs)} of {len(total)} CAFs across {obs.patient_id.nunique()} patients", flush=True)
    cells, fits, features = fit(obs, x, symbols, roots)
    cells.index.name = "atlas_id"
    primary = fits["pseudotime_patient"]
    patients = patient_table(cells, primary)
    patients["available"] = total.patient_id.value_counts()
    fits.update(changes(patients))
    study = []
    for batch, p in patients.groupby("batch"):
        sub = cells[cells.batch == batch]
        study.append(dict(batch=batch, patients=len(p), available=int(p.available.sum()), sampled=len(sub),
                          connected=int(sub.connected.sum()), same_study=float(sub.same_study.mean()),
                          same_patient=float(sub.same_patient.mean()), **changes(p)))
    comparisons, agreement = [], []
    feature_sets = {"primary": features.to_numpy()}

    def add(name, new, details, column="pseudotime"):
        root = details[column + "_patient"]
        stats, by_person = compare(cells, new, primary, root, column)
        agreement.append(by_person.assign(comparison=name))
        end = changes(patient_table(new, root, column, invert=column == "reverse"))
        comparisons.append(dict(comparison=name, root_patient=root, root_cell=details[column + "_root"],
                                sampled=details["sampled"], connected=details["connected"],
                                components=details["components"], same_study=details["same_study"],
                                same_patient=details["same_patient"], **stats, **end))

    add("alternate", cells, fits, "alternate")
    add("reverse", cells, fits, "reverse")
    for study_name in [None, *sorted(obs.batch.unique())]:
        label = "study_centered" if study_name is None else "omit_" + study_name
        print(label, flush=True)
        keep = np.ones(len(obs), dtype=bool) if study_name is None else obs.batch.ne(study_name).to_numpy()
        new, results, genes = fit(obs.loc[keep], x[keep], symbols, roots, center=study_name is None)
        feature_sets[label] = genes.to_numpy()
        add(label, new, results)
    checks = classify(fits, comparisons)
    require(not set(EXCLUDE).intersection(np.concatenate(list(feature_sets.values()))), "Reserved gene retained")
    report = dict(available=len(total), patients=len(patients), studies=len(study), seed=SEED,
                  per_patient_cap=CAP, neighbors=K, exclude=EXCLUDE, matrix_panel=MATRIX,
                  resident_panel=RESIDENT, roots=ROOTS, primary=fits, stability=comparisons,
                  checks=checks, passes_minimum_checks=all(checks.values()))
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    export(cells, "cells", index=True)
    export(patients, "patients", index=True)
    export(pd.DataFrame(study), "studies")
    export(pd.DataFrame(comparisons), "stability")
    export(pd.concat(agreement, ignore_index=True), "agreement")
    export(pd.DataFrame(feature_sets), "genes")
    (WORK / "trajectory.json").write_text(text + "\n", encoding="utf8")
    print(checks)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
