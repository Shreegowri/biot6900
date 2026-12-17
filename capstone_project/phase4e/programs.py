"""Four disjoint CAF gene panels from the locked discovery factorization only.

Descriptive recurrence uses the original NMF perturbations and the full
specificity-adjusted loading vectors. Unselected features contribute zero.
The assignment maximizes summed cosine independently of top-ten membership,
original anchor choice, biology labels and any later panel translation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from audit.atlas import require
from phase2 import nmf
from phase6.atlas import align, locked

OUT = Path("work/phase4e")
FACTORS = (1, 2, 3, 4)


def profiles(loadings):
    """Columns are unit-normalized NMF components. Ties go to the lowest index."""
    genes = pd.Index(loadings.symbol)
    unit = loadings[[f"unit_{k}" for k in FACTORS]].to_numpy(dtype=float)
    require(genes.is_unique and genes.notna().all() and not set(genes) & nmf.RESERVED
            and len(genes) == 600 and np.isfinite(unit).all() and (unit >= 0).all()
            and np.allclose(np.linalg.norm(unit, axis=0), 1, atol=1e-10, rtol=0),
            "Invalid Phase 2 factor axes or loadings")
    spec = nmf.divide(unit**2, unit.sum(axis=1, keepdims=True))
    chosen = loadings.component.unique()
    require(len(chosen) == 1 and chosen[0] in FACTORS and
            np.allclose(spec[:, int(chosen[0])-1], loadings.specificity_adjusted,
                        atol=1e-12, rtol=0), "Specificity differs from original analysis")
    winner = np.argmax(unit, axis=1)
    rows = []
    for k in FACTORS:
        values = spec[:, k-1]
        valid = np.flatnonzero((winner == k-1) & (values > 0))
        top = valid[np.lexsort((genes.to_numpy()[valid], -values[valid]))[:10]]
        require(len(top) == 10, "Insufficient positive genes")
        for r, i in enumerate(top, 1):
            rows.append((k, genes[i], r, values[i]/values[top].sum()))
    panels = pd.DataFrame(rows, columns=["factor", "gene", "rank", "weight"])
    require(panels.gene.is_unique and np.allclose(panels.groupby("factor").weight.sum(), 1),
            "Overlapping or unnormalized panels")
    return panels, pd.DataFrame(spec, index=genes, columns=FACTORS)


def match(base, alternative):
    a, b = base.align(alternative, join="outer", axis=0, fill_value=0)
    u, v = a.to_numpy(), b.to_numpy()
    cosine = (u / np.linalg.norm(u, axis=0)).T @ (v / np.linalg.norm(v, axis=0))
    require(np.isfinite(cosine).all(), "Nonfinite factor similarity")
    rows, cols = linear_sum_assignment(cosine, maximize=True)
    return [(int(i+1), int(j+1), cosine[i, j], np.delete(cosine[i], j).max())
            for i, j in zip(rows, cols, strict=True)]


def study_scores(x, obs, genes, panels):
    """Summarize scores for eligible donors. Avoid treating CAFs as replicates."""
    people = obs[["patient_id", "batch"]].copy()
    people["features"] = np.diff(x.indptr)
    people["cells"] = 1
    for k, panel in panels.groupby("factor"):
        ix = genes.get_indexer(panel.gene)
        require((ix >= 0).all(), "Panel missing from discovery matrix")
        people[k] = x[:, ix] @ panel.weight.to_numpy()
    group = people.groupby(["batch", "patient_id"], observed=True)
    means = group[list(FACTORS)+["features"]].mean()
    means["cells"] = group.size()
    means = means.loc[means.cells >= 20].reset_index()
    require(means.patient_id.is_unique and len(means) == 76, "Invalid eligibility")
    rows = []
    for k in FACTORS:
        by = means.groupby("batch", observed=True)
        fitted = by[k].transform("mean")
        # Descriptive variance share. It cannot distinguish technical differences,
        # biopsy composition, sampling protocols and disease biology across cohorts.
        eta2 = ((fitted - means[k].mean())**2).sum() / ((means[k]-means[k].mean())**2).sum()
        rho = means[k].corr(means.features, method="spearman")
        for study, part in by:
            rows.append(dict(factor=k, study=study, donors=len(part), cells=int(part.cells.sum()),
                             median_donor_score=part[k].median() if len(part) >= 5 else np.nan,
                             all_donors_study_eta2=eta2,
                             all_donors_feature_count_spearman=rho))
    return pd.DataFrame(rows)


def audit(panels, base):
    x, obs, var = nmf.read_subset("primary/cafs", True)
    align(obs, locked("nmf_cells.tsv.gz").set_index("atlas_id"))
    require(set(obs.batch) == nmf.WITHOUT_WANG and len(obs) == 28452 and
            obs.patient_id.nunique() == 79, "Unexpected study or CAF roster")
    original = locked("nmf_stability.tsv").query("kind == 'study'").set_index("held_out_study")
    require(original.index.is_unique and set(original.index) == nmf.WITHOUT_WANG,
            "Unexpected original omissions")
    sources = study_scores(x, obs, var.index, panels)
    rows = []
    for study in sorted(nmf.WITHOUT_WANG):
        fitted = nmf.fit(x, obs, var.index, kind="study", omit=study)
        expected = original.loc[study]
        require(fitted.info["converged"] and not fitted.roster.batch.eq(study).any() and
                all(expected[k] == fitted.info[k] for k in ("n_cells", "train_patients",
                    "iterations", "seed", "component", "supported_genes")) and
                np.isclose(expected.relative_error, fitted.info["relative_error"], atol=1e-9, rtol=0),
                "Original study omission did not reproduce")
        alt, vectors = profiles(fitted.loadings)
        for k, j, cosine, runner in match(base, vectors):
            genes = set(panels.loc[panels.factor.eq(k), "gene"])
            refit = alt.loc[alt.factor.eq(j), "gene"].tolist()
            common = len(genes.intersection(refit))
            if k == 4 and j == expected.component:
                require(np.isclose(cosine, expected.cosine, rtol=0, atol=1e-9),
                        "Changed original remodeling cosine")
            rows.append(dict(factor=k, omitted_study=study, train_donors=fitted.info["train_patients"],
                             train_cells=fitted.info["n_cells"], matched_factor=j, cosine=cosine,
                             best_other_cosine=runner, shared=common, jaccard=common/(20-common),
                             refit_genes=",".join(refit)))
    checks = pd.DataFrame(rows).sort_values(["factor", "omitted_study"])
    require(len(checks) == 20 and checks.groupby("omitted_study").matched_factor.nunique().eq(4).all(),
            "Incomplete one-to-one matching")
    for name, table in [("program_stability", checks), ("program_studies", sources)]:
        table.to_csv(OUT/f"{name}.tsv", sep="\t", index=False, float_format="%.12g", lineterminator="\n")
    print(checks.groupby("factor")[["cosine", "shared"]].agg(["min", "max"]))
    print(sources.groupby("factor")[["all_donors_study_eta2", "all_donors_feature_count_spearman"]].first())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels-only", action="store_true")
    args = parser.parse_args()
    panels, base = profiles(locked("nmf_loadings.tsv"))
    OUT.mkdir(parents=True, exist_ok=True)
    panels.to_csv(OUT/"programs.tsv", sep="\t", index=False, lineterminator="\n")
    for k, part in panels.groupby("factor"):
        print(k, " ".join(part.gene), flush=True)
    if not args.panels_only:
        with threadpool_limits(limits=1):
            audit(panels, base)


if __name__ == "__main__":
    main()
