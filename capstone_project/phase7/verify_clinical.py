"""Check the clinical fits against the selected panels and original trial measurements.

Run python -m phase7.verify_clinical after the local fits. The checker
reconstructs training-only scaling and the outer ridge score equations
from the trial assay, without refitting. It audits the neural policy and
shared controls. Split hashes and masking checks cannot, by themselves,
prove full isolation of every unrecorded intermediate computation.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from audit.atlas import require
from audit.snapshot import fingerprint
from phase4.features import load
from phase4b.experiment import masked
from phase4c.verify import _metrics, _pair
from phase4d.expression import expression
from phase4e.clinical import ALPHA, GRID, RECEPTORS
from phase4e.verify import FIELDS, KEYS, read

OUT = Path("work/phase7/clinical")
OLD = Path("evidence/phase4f")
ALIASES = {"M1": "category_alone", "M2": "rna_alone", "B": "rna_PI"}
METRICS = [*FIELDS, "calibration_slope"]


def descriptor():
    audit = json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    models = audit["models"]
    expected = {f"{family}_{key}" for family in ("ridge", "nn") for key in ALIASES}
    require(expected <= set(models) and "M0" not in models
            and audit["patients"] == 955 and audit["groups"] == 953 and audit["events"] == 307
            and audit["folds"] == 100 and audit["repeats"] == 20
            and audit["ridge_grid"] == list(GRID) and audit["nn_alpha"] == ALPHA
            and audit["nn_starts"] == 2, "Changed reference arms, roster or learning policy")
    for name, spec in models.items():
        family, key = name.split("_", 1)
        require(family in {"ridge", "nn"} and models["ridge_"+key] == spec
                and key in audit["predictors"], f"Invalid model entry {name}")
    require(set(audit["predictors"]) == {k[6:] for k in models if k.startswith("ridge_")},
            "Unexpected predictor inventory")
    return audit


def roster(meta, pred, names):
    lock = json.loads(Path("evidence/phase4b/fingerprints.json").read_text(encoding="utf8"))
    require(fingerprint(OUT/"splits.tsv") == lock["splits.tsv"], "Grouped split fingerprint differs")
    splits = read(OUT/"splits.tsv")
    require(len(meta) == 955 and meta.index.is_unique and meta.group.nunique() == 953
            and meta.pcr.sum() == 307 and set(meta.pcr) == {0, 1}
            and len(splits) == 95500 and len(pred) == 19100
            and set(pred) == {*KEYS, *names}
            and np.array_equal(pred.patient_id, np.tile(meta.index, 20))
            and np.array_equal(pred["repeat"], np.repeat(np.arange(20), len(meta))),
            "Cohort, model or repeat roster differs")
    test = splits.loc[splits.inner.eq(-1), KEYS].sort_values(["repeat", "patient_id"])
    require(pred[KEYS].equals(test.reset_index(drop=True)), "Incorrect assessment membership")
    p = pred[names].to_numpy(dtype=float)
    require(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Invalid probabilities")
    return splits


def trial_inputs(raw, audit, example):
    """Align raw assay and panels to the logged transformation names."""
    genes = list(example["genes"])
    measured = expression(genes, raw, keep_incomplete=True)
    require(set(measured) == set(genes) and set(RECEPTORS) <= set(genes)
            and raw.index.equals(measured.index), "Changed trial expression axis")
    panels = audit["panels"]
    require(set(example["scores"]) == set(panels), "Changed panel score names")
    for panel in panels.values():
        require(panel and len(panel) == len(set(panel)) and set(panel) <= set(genes),
                "Duplicate or missing panel contributor")
    standard = raw.columns[:13].tolist()
    blocks = {"C": standard, "A": standard[2:], "Q": list(RECEPTORS)}
    blocks.update({key: [key] for key in panels})
    for key, names in audit["predictors"].items():
        spec = audit["models"]["ridge_"+key].split()
        expected = [s for tok in spec for s in blocks[tok]]
        require(names == expected and len(names) == len(set(names)), f"Feature order drift in {key}")
    return raw[standard], measured[genes], panels


def transform(data, logged, tr):
    """Reconstruct each training mean and SD independently of the fit code."""
    clinical, x, panels = data
    means = x.iloc[tr].mean()
    require(set(logged["imputation"]) == set(x) and np.isfinite(means).all(),
            "Unobserved training gene or changed imputation roster")
    np.testing.assert_allclose(means, [logged["imputation"][k] for k in x], atol=1e-10, rtol=0)

    def standardize(frame, key):
        require(set(frame) == set(logged[key]), f"Inconsistent preprocessing for {key}")
        mean, sd = frame.iloc[tr].mean(), frame.iloc[tr].std(ddof=0)
        require(np.isfinite(mean).all() and np.isfinite(sd).all() and sd.gt(0).all(),
                "Non-finite or degenerate training features")
        values = [[logged[key][c]["mean"], logged[key][c]["sd"]] for c in frame]
        np.testing.assert_allclose(np.column_stack([mean, sd]), values, atol=1e-10, rtol=0)
        return (frame - mean)/sd

    z = standardize(x.fillna(means), "genes")
    panel_mean = pd.DataFrame({k: z[v].mean(axis=1) for k, v in panels.items()})
    return pd.concat([clinical, z[list(RECEPTORS)], standardize(panel_mean, "scores")],
                     axis=1, verify_integrity=True)


def ridge_check(name, fit, features, labels, tr, te, observed):
    """Stationarity with training labels and the selected penalty, then held predictions."""
    errors = np.asarray(fit["inner_brier"], dtype=float)
    b = np.asarray(fit["coefficients"], dtype=float)
    require(errors.shape == (len(GRID),) and np.isfinite(errors).all()
            and errors.min() >= 0 and errors.max() <= 1 and fit["chosen"] == GRID[errors.argmin()]
            and b.shape == (features.shape[1]+1,) and np.isfinite(b).all()
            and 0 <= fit["gradient"] <= 1e-8 and 0 <= fit["iterations"] < 60,
            f"Invalid ridge fit for {name}")
    x = np.column_stack([np.ones(len(features)), features])
    p = expit(x @ b)
    score = x[tr].T @ (p[tr] - labels[tr]) + np.r_[0., b[1:] / fit["chosen"]]
    require(np.max(np.abs(score))/len(tr) <= 1.001e-8, f"Training score mismatch for {name}")
    np.testing.assert_allclose(p[te], observed, atol=1e-10, rtol=0,
                               err_msg=f"Outer ridge predictions differ for {name}")

def traces(meta, raw, splits, pred, audit):
    history = json.loads((OUT/"history.json").read_text(encoding="utf8"))
    require(set(history) == {f"{r}_{f}" for r in range(20) for f in range(5)},
            "Unexpected training trace keys")
    data = trial_inputs(raw, audit, history["0_0"]["preprocessing"])
    groups, y = meta.group.to_numpy(), meta.pcr.to_numpy(int)
    warnings = 0
    for (r, f), block in splits.groupby(["repeat", "fold"]):
        folds = block.inner.to_numpy()
        require(np.array_equal(block.patient_id, meta.index) and np.array_equal(block.group, groups)
                and set(folds) == {-1, 0, 1, 2, 3} and block.seed.nunique() == 1,
                "Identity, grouping, fold or seed mismatch")
        run = history[f"{r}_{f}"]
        tr = np.flatnonzero(folds >= 0)
        te = np.flatnonzero(folds < 0)
        labels = masked(y, tr, te)
        require(np.array_equal(labels[tr], y[tr]) and (labels[te] == -1).all(), "Label mask changed")
        observed = pred.iloc[r*len(meta) + te]
        np.testing.assert_allclose(observed.M0, y[tr].mean(), atol=1e-14, rtol=0,
                                   err_msg=f"Training prevalence differs in {r}_{f}")
        digests = []
        for j in range(4):
            a = np.flatnonzero((folds >= 0) & (folds != j))
            b = np.flatnonzero(folds == j)
            require(np.array_equal(np.sort(np.r_[a, b]), tr) and (labels[np.r_[a, b]] >= 0).all(),
                    "Inner fold includes held observations")
            digests.append(_pair(a, b, a, b, groups))
        require(run["seed"] == block.seed.iat[0] and run["outer"] == _pair(tr, te, tr, te, groups)
                and run["inner"] == digests and set(run["fits"]) == set(audit["models"]),
                "Training history disagrees with locked split")
        x = transform(data, run["preprocessing"], tr)
        for name, fit in run["fits"].items():
            if name.startswith("ridge_"):
                ridge_check(name, fit, x[audit["predictors"][name[6:]]], labels, tr, te, observed[name])
            else:
                require(fit["alpha"] == ALPHA and type(fit["warnings"]) is int
                        and fit["warnings"] >= 0, f"Invalid NN policy for {name} in {r}_{f}")
                warnings += fit["warnings"]
    require(warnings == audit["nn_warnings"], "Neural network warning count differs")
    return warnings


def prevalence_metrics(y, p):
    """Use tied rank/threshold groups. Slope is not a target for fold prevalence."""
    cases = y == 1
    n = cases.sum()
    require((p > 0).all() and (p < 1).all(), "Degenerate outer training rate")
    auc = (rankdata(p)[cases].sum() - n*(n+1)/2) / (n*(len(y)-n))
    ap = sum(np.mean(y[p >= threshold]) * np.sum((p == threshold) & cases)
             for threshold in np.unique(p)) / n
    return np.mean((p-y)**2), auc, ap, -np.where(cases, np.log(p), np.log1p(-p)).mean(), p.mean()


def replay(meta, pred, names):
    m = read(OUT/"metrics.tsv").set_index(["model", "repeat"], verify_integrity=True).sort_index()
    s = read(OUT/"summary.tsv").set_index("model", verify_integrity=True)
    expected = pd.MultiIndex.from_product([sorted(names), range(20)])
    require(m.index.equals(expected) and m.n.eq(955).all() and m.events.eq(307).all()
            and set(s.index) == set(names) and np.isfinite(m[FIELDS]).all().all(),
            "Metric roster, finite values or patient counts differ")
    y = meta.pcr.to_numpy(float)
    for r, frame in pred.groupby("repeat"):
        for model in names:
            row = m.loc[(model, r)]
            p = frame[model].to_numpy(float)
            checks = prevalence_metrics(y, p) if model == "M0" else _metrics(y, p, row.calibration_slope)
            np.testing.assert_allclose(checks, row[FIELDS].to_numpy(float), atol=1e-11, rtol=0,
                                       err_msg=f"Metric mismatch in {model} repeat {r}")
    for model in names:
        columns = FIELDS if model == "M0" else METRICS
        values = m.loc[model, columns].to_numpy(float)
        for suffix, scores in [("", values.mean(0)), ("_sd", values.std(0, ddof=1))]:
            reported = s.loc[model, [key + suffix for key in columns]].to_numpy(float)
            np.testing.assert_allclose(reported, scores, atol=1e-11, rtol=0, equal_nan=False,
                                       err_msg=f"Summary mismatch for {model}")
    return m, s


def controls(pred, m, s):
    old_m = read(OLD/"metrics.tsv").set_index(["model", "repeat"], verify_integrity=True)
    old_s = read(OLD/"summary.tsv").set_index("model", verify_integrity=True)
    local = Path("work/phase4f/predictions.tsv")
    old_p = read(local) if local.is_file() else None
    if old_p is not None:
        require(old_p[KEYS].equals(pred[KEYS]), "Phase 4F assignment mismatch")
    for family in ("ridge", "nn"):
        # Across designs, BLAS reductions on different-width gene blocks
        # shifted the I-score center by <=6.1e-15. The two-start L-BFGS
        # predictor amplified that drift to <=7.3e-9 on individual cases.
        # Allow numerical tolerance only for comparing separate fits.
        # Within-run replay stays at 1e-11 and rank metrics must agree.
        tolerance = 1e-8 if family == "nn" else 1e-10
        for alias, prior in ALIASES.items():
            name, old = f"{family}_{alias}", f"{family}_{prior}"
            pd.testing.assert_frame_equal(m.loc[name].sort_index(), old_m.loc[old].sort_index(),
                                          check_exact=False, rtol=0, atol=tolerance)
            ranks = ["roc_auc", "average_precision"]
            np.testing.assert_allclose(m.loc[name, ranks].sort_index(), old_m.loc[old, ranks].sort_index(),
                                       rtol=0, atol=1e-12)
            pd.testing.assert_series_equal(s.loc[name], old_s.loc[old], check_names=False,
                                           check_exact=False, rtol=0, atol=tolerance)
            if old_p is not None:
                np.testing.assert_allclose(pred[name], old_p[old], atol=tolerance, rtol=0,
                                           err_msg=f"Phase 4F probabilities differ for {name}")
                print(f"{name} maximum cross-run probability difference "
                      f"{np.max(np.abs(pred[name] - old_p[old])):.3g}")
    print("Verified six Phase 4F controls", "including probabilities." if old_p is not None
          else "using released aggregates.")


def main():
    meta, raw, _ = load()
    audit = descriptor()
    names = ["M0", *audit["models"]]
    pred = read(OUT/"predictions.tsv")
    splits = roster(meta, pred, names)
    with threadpool_limits(limits=1):
        warnings = traces(meta, raw, splits, pred, audit)
        m, s = replay(meta, pred, names)
    controls(pred, m, s)
    print(f"Verified {len(pred):,} held assessments, 100 outer and 400 inner folds, M0 rates, "
          f"outer ridge score equations, {len(m):,} metric rows and {len(s)} summaries. "
          f"NN warnings: {warnings}.")


if __name__ == "__main__":
    main()
