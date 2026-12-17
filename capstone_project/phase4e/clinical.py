"""Exploratory clinical extension on the 955 locked participants.

Each lineage proxy averages the first six uniquely mapped, complete genes in
the Phase 4D atlas rank order. The four disjoint CAF panels retain their own
gene identities with equal weights. HSPA1B is absent from the trial and Wu
comparison panels. Observed partial gaps are filled by training means only.
Panel overlap is recorded in audit.json. No outside response-trained panels.

Ridge uses the original four-way inner Brier tuning in each outer fold. The
MLP uses two eight-unit tanh starts at fixed alpha 10, informed by Phase 4C.
There is no NN tuning, bootstrap, clinical threshold or model selection here.
"""
import os
for lib in ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "NUMBA", "BLIS"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from audit.atlas import require
from audit.snapshot import fingerprint
from phase4.features import load
from phase4 import models as m
from phase4b.design import prepare as prepare_splits
from phase4b.experiment import masked
from phase4c.neural import predict as neural
from phase4c.evaluate import _metrics, METRICS
from phase4d.expression import expression
from phase4e.programs import profiles, locked


OUT = Path("work/phase4e")
MARKERS = Path("evidence/phase4d/atlas_markers.tsv")
LINEAGES = ("caf", "tnk", "b", "myeloid", "endo", "mural")
RECEPTORS = ("ESR1", "PGR", "ERBB2")
PROGRAMS = ("d1", "d2", "d3", "d4")
GRID = tuple(z["C"] for z in m.GRIDS["ridge"])
ALPHA = 10.
BOTH = {
    "M1": "C", "CPI": "C P I", "clinical": "C Q", "base": "C Q P I",
    "replace": "A Q P I", "atlas": "C Q T", "tissue": "C Q P T", "full": "C Q P T F",
    "test": "C Q P I d1 d2 d3 d4", "enriched": "C Q P T F d1 d2 d3 d4",
    "raw": "C Q P I H", "rawOnly": "C Q H",
}
VARIANTS = {
    **BOTH, **{"base_" + d: "C Q P I " + d for d in PROGRAMS},
    "base_d34": "C Q P I d3 d4", "clinical_d": "C Q d1 d2 d3 d4",
    "tissue_d": "C Q P T d1 d2 d3 d4",
}
MODELS = {**{"ridge_" + k: v for k, v in VARIANTS.items()},
          **{"nn_" + k: v for k, v in BOTH.items()}}


def _save(frame, name, output_dir=OUT):
    frame.to_csv(output_dir / (name + ".tsv"), sep="\t", index=False, lineterminator="\n",
                 float_format="%.17g")


def _json(name, data, output_dir=OUT):
    (output_dir / (name + ".json")).write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")


def prepare(raw, w, *, output_dir=OUT, programs_path=OUT/"programs.tsv", variants=VARIANTS):
    programs = pd.read_csv(programs_path, sep="\t").sort_values(["factor", "rank"])
    original, _ = profiles(locked("nmf_loadings.tsv"))
    keys = ["factor", "gene", "rank"]
    require(programs[keys].reset_index(drop=True).equals(original[keys]) and programs.gene.is_unique,
            "Unexpected discovery program identities")
    atlas = pd.read_csv(MARKERS, sep="\t").sort_values(["lineage", "rank"])
    atlas = atlas[atlas.lineage.isin(LINEAGES)]
    require(len(atlas) == 90 and atlas.gene.is_unique and not atlas.duplicated(["lineage", "rank"]).any(),
            "Unexpected atlas markers")
    panels = {"P": w.index[w.proliferation.gt(0)].tolist(), "I": w.index[w.immune.gt(0)].tolist()}
    requested = list(dict.fromkeys([*panels["P"], *panels["I"], *RECEPTORS,
                                    *programs.gene, *atlas.gene]))
    x = expression(requested, raw, keep_incomplete=True)
    missing = x.isna().sum()
    complete = set(missing.index[missing == 0])
    require(x.index.equals(raw.index) and len(x) == 955 and set(programs.gene) - set(x) == {"HSPA1B"}
            and set([*RECEPTORS, *panels["P"], *panels["I"]]) <= complete
            and len(panels["P"]) == 5 and len(panels["I"]) == 6, "Assay coverage changed")
    for name in LINEAGES:
        panel = atlas.loc[atlas.lineage.eq(name) & atlas.gene.isin(complete), "gene"].head(6)
        require(len(panel) == 6, "Insufficient atlas features")
        panels[name] = panel.tolist()
    for i, d in enumerate(PROGRAMS, 1):
        panels[d] = programs.loc[programs.factor.eq(i) & programs.gene.isin(x.columns), "gene"].tolist()
    genes = [g for d in PROGRAMS for g in panels[d]]
    require([len(panels[d]) for d in PROGRAMS] == [10, 9, 10, 10]
            and len(set(genes)) == 39
            and set(genes).isdisjoint([*RECEPTORS, *panels["P"], *panels["I"]]),
            "Program genes overlap one another or the clinical reference")
    names = list(dict.fromkeys([*RECEPTORS, *(g for p in panels.values() for g in p)]))
    require(not set(names) & {"FAP", "LRRC15"} and raw.columns[:3].tolist() == ["hr", "her2", "mp"]
            and raw.columns[3:13].str.startswith("arm_").all(), "Unapproved inputs")
    idx = {k: [names.index(g) for g in panel] for k, panel in panels.items()}
    idx.update(H=[names.index(g) for g in genes], Q=[names.index(g) for g in RECEPTORS])
    shared = {d: {k: sorted(set(panels[d]) & set(panels[k])) for k in LINEAGES} for d in PROGRAMS}
    require({(d, k): g for d in PROGRAMS for k, g in shared[d].items() if g} ==
            {("d4", "caf"): ["COL1A1", "COL1A2", "COL3A1"]}, "Atlas overlap changed")
    feature = {"C": raw.columns[:13].tolist(), "A": raw.columns[2:13].tolist(),
               "Q": list(RECEPTORS), "H": genes, "T": list(LINEAGES[1:]), "F": ["caf"],
               **{k: [k] for k in ("P", "I", *PROGRAMS)}}
    feature.update({k: [k] for k in LINEAGES})
    labels = {k: [s for j in v.split() for s in feature[j]] for k, v in variants.items()}
    require(all(len(cols) == len(set(cols)) for cols in labels.values()), "Repeated predictors")
    inventory = [dict(panel=k, symbol=g, rank=i, weight=1. / len(panel), missing=int(missing[g]))
                 for k, panel in panels.items() for i, g in enumerate(panel, 1)]
    _save(pd.DataFrame(inventory), "panel_genes", output_dir)
    audit = dict(program_atlas_overlap=shared, programs_omitted=["HSPA1B"],
                 panel_sizes={k: len(v) for k, v in panels.items()},
                 atlas_policy="first six complete mapped genes in discovery rank order",
                 missing={g: int(missing[g]) for g in names if missing[g]},
                 rows_with_gaps=int(x[names].isna().any(axis=1).sum()),
                 max_gaps=int(x[names].isna().sum(axis=1).max()), raw_program_genes=len(genes),
                 predictors=labels, panels=panels, receptor_genes=list(RECEPTORS))
    data = (raw.iloc[:, :13].to_numpy(float), x[names].to_numpy(float), idx, names)
    return data, audit


def transform(data, train, valid, record=False):
    """Impute using observed training means, scale genes, then rescale panel means."""
    clinical, x, idx, names = data
    n = len(train)
    rows = np.r_[train, valid]
    means = np.nanmean(x[train], axis=0)
    require(np.isfinite(means).all(), "Unmeasured training gene")
    filled = np.where(np.isnan(x[rows]), means, x[rows])
    weights = np.ones(n)
    mu, sd = m._moments(filled[:n], weights)
    z = m._zscore(filled, mu, sd)
    pnames = [k for k in idx if k not in ("Q", "H")]
    scores = np.column_stack([z[:, idx[k]].mean(axis=1) for k in pnames])
    center, scale = m._moments(scores[:n], weights)
    scores = m._zscore(scores, center, scale)
    b = {k: scores[:, [i]] for i, k in enumerate(pnames)}
    b.update(C=clinical[rows], A=clinical[rows, 2:], Q=z[:, idx["Q"]])
    # The later biologically screened registry has no automatic all-gene or
    # pooled lineage blocks. Keep the historical aliases for 4E and 4F only.
    if "H" in idx:
        b.update(H=z[:, idx["H"]], T=np.hstack([b[k] for k in LINEAGES[1:]]), F=b["caf"])
    require(all(np.isfinite(v).all() for v in b.values()), "Nonfinite transformed predictors")
    diag = {}
    if record:
        diag = dict(imputation=dict(zip(names, means.tolist())), genes=m._params(names, mu, sd),
                    scores=m._params(pnames, center, scale))
    return b, diag


def _init(data, meta, splits):
    global DATA, IDS, GROUPS, Y, SPLITS, LIMIT
    LIMIT = threadpool_limits(limits=1)
    DATA, IDS, GROUPS, Y, SPLITS = data, meta.index, pd.factorize(meta.group)[0], meta.pcr.to_numpy(int), splits


def _matrix(blocks, spec):
    return np.hstack([blocks[k] for k in spec.split()])


def _ridge(x, y, c):
    n = len(y)
    coef, iterations, gradient = m._ridge(x[:n], y, np.ones(n), c)
    return expit(coef[0] + x[n:] @ coef[1:]), dict(
        coefficients=coef.tolist(), iterations=int(iterations), gradient=float(gradient))


def _fold(i, *, variants=VARIANTS, both=BOTH):
    rep, f, seed, tr, te, inner = SPLITS[i]
    m._separate(tr, te, GROUPS)
    verified = m._check_splits(tr, inner, GROUPS)
    y = masked(Y, tr, te)
    require(len(verified) == 4 and (y[te] == -1).all(), "Leaked labels")
    errors = {k: np.zeros(len(GRID)) for k in variants}
    for a, v in verified:
        blocks, _ = transform(DATA, a, v)
        for key, spec in variants.items():
            x = _matrix(blocks, spec)
            for j, c in enumerate(GRID):
                p, _ = _ridge(x, y[a], c)
                errors[key][j] += np.square(p - y[v]).sum()
    blocks, diag = transform(DATA, tr, te, True)
    if i == 0:
        single, _ = transform(DATA, tr, te[:1])
        for k in single:
            np.testing.assert_allclose(single[k], blocks[k][:len(tr)+1], atol=1e-11, rtol=1e-11)
    # Collect all output columns before constructing the frame. Inserting them
    # one at a time fragments the DataFrame for the larger lineage ablation.
    pred = dict(repeat=rep, fold=f, patient_id=IDS[te])
    history = dict(seed=int(seed), outer=m._audit_pair(tr, te),
                   inner=[m._audit_pair(a, v) for a, v in verified], preprocessing=diag, fits={})
    for k, spec in variants.items():
        loss = errors[k] / len(tr)
        require(np.isfinite(loss).all(), "Invalid tuning")
        c = GRID[int(loss.argmin())]
        x = _matrix(blocks, spec)
        p, trace = _ridge(x, y[tr], c)
        pred["ridge_" + k] = p
        history["fits"]["ridge_" + k] = dict(chosen=c, inner_brier=loss.tolist(), **trace)
        if k in both:
            pred["nn_" + k], warnings = neural(x[:len(tr)], y[tr], x[len(tr):],
                                               setting=ALPHA, seed=seed)
            history["fits"]["nn_" + k] = dict(alpha=ALPHA, warnings=warnings)
    return pd.DataFrame(pred), history


def run(jobs=14, *, output_dir=OUT, programs_path=OUT/"programs.tsv", variants=VARIANTS, both=BOTH):
    output_dir.mkdir(exist_ok=True, parents=True)
    require(both.items() <= variants.items(), "Inconsistent neural and ridge definitions")
    meta, raw, w = load()
    data, audit = prepare(raw, w, output_dir=output_dir, programs_path=programs_path, variants=variants)
    return evaluate(meta, data, audit, jobs, output_dir, variants, both)


def evaluate(meta, data, audit, jobs, output_dir, variants, both, *, prevalence=False):
    """Shared assessment engine. Only the caller defines the frozen feature blocks."""
    require(both.items() <= variants.items(), "Different features across learner families")
    models = {**{"ridge_" + k: v for k, v in variants.items()},
              **{"nn_" + k: v for k, v in both.items()}}
    splits = prepare_splits(meta, output_dir)
    lock = json.loads(Path("evidence/phase4b/fingerprints.json").read_text(encoding="utf8"))
    require(len(splits) == 100 and fingerprint(output_dir / "splits.tsv") == lock["splits.tsv"],
            "Original group splits changed")
    print("Verified programs, original 955 patients and grouped partitions.", flush=True)
    frames, history = [], {}
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(data, meta, splits)) as pool:
        fit = partial(_fold, variants=variants, both=both)
        for frame, trace in pool.map(fit, range(len(splits))):
            frames.append(frame)
            history[f"{frame['repeat'].iat[0]}_{frame.fold.iat[0]}"] = trace
            if len(frames) % 10 == 0:
                print(len(frames), "outer folds complete", flush=True)
    pred = pd.concat(frames, ignore_index=True).sort_values(["repeat", "patient_id"]).reset_index(drop=True)
    scored = list(models)
    if prevalence:
        null = np.full((20, len(meta)), np.nan)
        for r, f, seed, tr, te, inner in splits:
            null[r, te] = meta.pcr.to_numpy()[tr].mean()
        pred["M0"] = null.ravel()
        scored.insert(0, "M0")
    pred = pred[["repeat", "fold", "patient_id", *scored]]
    p = pred[scored].to_numpy(float)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            and np.array_equal(pred.patient_id, np.tile(meta.index, 20))
            and np.array_equal(pred["repeat"], np.repeat(np.arange(20), len(meta))),
            "Unexpected out-of-fold predictions")
    _save(pred, "predictions", output_dir)
    _json("history", history, output_dir)
    warnings = sum(rec["warnings"] for h in history.values() for rec in h["fits"].values()
                   if "warnings" in rec)
    audit.update(patients=len(meta), groups=int(meta.group.nunique()), events=int(meta.pcr.sum()),
                 repeats=20, folds=len(splits), models=models, ridge_grid=GRID,
                 nn_alpha=ALPHA, nn_starts=2, nn_warnings=warnings,
                 nn_policy="fixed, informed by Phase 4C, no tuning or post-hoc calibration",
                 imputation="training mean before training population SD, score standardized again")
    _json("audit", audit, output_dir)
    metrics = pd.DataFrame(_metrics(meta, pred, names=scored))
    if prevalence:
        metrics.loc[metrics.model.eq("M0"), "calibration_slope"] = np.nan
    _save(metrics, "metrics", output_dir)
    groups = metrics.groupby("model")[list(METRICS)]
    summary = groups.mean().join(groups.std(ddof=1).add_suffix("_sd")).loc[scored].reset_index()
    _save(summary, "summary", output_dir)
    print(f"Saved {len(metrics)} model-repeat estimates. NN warnings: {warnings}.", flush=True)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=14)
    run(parser.parse_args().jobs)
