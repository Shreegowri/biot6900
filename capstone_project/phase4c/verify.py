"""Read-only Phase 4C audit against the locked Phase 4B archive. No predictor fits."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata

from audit.atlas import require
from audit.snapshot import fingerprint
from phase4.features import load
from phase4b.design import MODELS as ARCHIVED
from phase4c.spec import ALL, BLOCKS, NEW, ROOT, SCORES

KEYS = ["repeat", "fold", "patient_id"]
MEASURES = ["brier", "roc_auc", "average_precision", "log_loss",
            "calibration_slope", "mean_prediction"]
GRID_SIZE = {"ridge": 4, "xgb": 8, "svm": 6, "nn": 2}


def _read(path):
    return pd.read_csv(path, sep="\t", dtype={"patient_id": str, "group": str},
                       float_precision="round_trip", keep_default_na=False, na_values=[""])


def _archive():
    lock = json.loads(Path("evidence/phase4b/fingerprints.json").read_text(encoding="utf8"))
    files = [Path("work/phase4b") / name for name in ("splits.tsv", "predictions.tsv")]
    for path in files:
        require(fingerprint(path) == lock[path.name], f"Changed Phase 4B archive {path.name}")
    return tuple(_read(path) for path in files)


def _predictions(meta, archived):
    pred = _read(ROOT / "predictions.tsv")
    require(set(pred) == {*KEYS, *ALL} and len(pred) == len(meta) * 20
            and np.array_equal(pred["repeat"], np.repeat(np.arange(20), len(meta)))
            and np.array_equal(pred.patient_id, np.tile(meta.index, 20)),
            "Unexpected model, patient or repeat roster")
    require(pred[KEYS].equals(archived[KEYS])
            and np.array_equal(pred[list(ARCHIVED)], archived[list(ARCHIVED)]),
            "Unequal keys, fold labels or predictions for a Phase 4B comparator")
    probs = pred[list(ALL)].to_numpy(dtype=float)
    require(np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1,
            "Invalid held-out probabilities")
    return pred


def _pair(train, held, tr, va, groups):
    """Compare row positions to the independent assignment file before hashing."""
    require(np.array_equal(train, tr) and np.array_equal(held, va)
            and np.issubdtype(np.asarray(train).dtype, np.integer)
            and np.issubdtype(np.asarray(held).dtype, np.integer)
            and not set(groups[tr]).intersection(groups[va]), "Changed split or group overlap")

    def digest(rows):
        return hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()

    return dict(n_train=len(tr), n_valid=len(va), train_sha256=digest(tr), valid_sha256=digest(va))


def _features(raw, w):
    fields = {k: [v] for k, v in SCORES.items()}
    fields.update(C=raw.columns[:13].tolist(), G=w.index[w.nmf > 0].tolist(),
                  X=["nmf_x_proliferation", "nmf_x_immune", "nmf_x_fibroblast"])
    require(len(fields["G"]) == 20 and not {"FAP", "LRRC15"}.intersection(w.index),
            "Wrong remodeling panel")
    return {v: [column for block in ids for column in fields[block]]
            for v, ids in BLOCKS.items()}


def _history(meta, raw, w, splits, assignments, pred):
    history = json.loads((ROOT / "history.json").read_text(encoding="utf8"))
    keys = [(r, f) for r in range(20) for f in range(5)]
    require(len(assignments) == len(meta)*100 and set(history) == {f"{r}_{f}" for r, f in keys}
            and [(r, f) for r, f, *_ in splits] == keys, "Unexpected nested split roster")
    names = _features(raw, w)
    groups = meta.group.to_numpy()
    warnings = {family: 0 for family in GRID_SIZE}
    for k, (r, f, seed, tr, te, inner) in enumerate(splits):
        audit = assignments.iloc[k*len(meta):(k+1)*len(meta)]
        labels = audit.inner.to_numpy()
        require(audit["repeat"].eq(r).all() and audit.fold.eq(f).all()
                and audit.seed.eq(seed).all() and np.array_equal(audit.patient_id, meta.index)
                and np.array_equal(audit.group, groups) and set(labels) == {-1, 0, 1, 2, 3}
                and len(inner) == 4 and np.array_equal(labels == -1,
                    pred.fold.to_numpy()[r*len(meta):(r+1)*len(meta)] == f),
                "Fold key, seed, identity or membership differs from the locked archive")
        outer = _pair(tr, te, np.flatnonzero(labels >= 0), np.flatnonzero(labels == -1), groups)
        pairs = [_pair(a, b, np.flatnonzero((labels >= 0) & (labels != j)),
                       np.flatnonzero(labels == j), groups) for j, (a, b) in enumerate(inner)]
        runs = history[f"{r}_{f}"]
        require(set(runs) == set(NEW), "Missing or extra tuning histories")
        for name, run in runs.items():
            family, variant = name.split("_")
            require(run["seed"] == seed and run["features"] == names[variant]
                    and run["outer_split"] == outer and run["inner_splits"] == pairs,
                    f"Seed, inputs or training trace differs for {name} in {r}_{f}")
            loss = np.asarray(run["inner_brier"], dtype=float)
            require(loss.shape == (GRID_SIZE[family],) and np.isfinite(loss).all()
                    and loss.min() >= 0 and loss.max() <= 1 and type(run["chosen"]) is int
                    and run["chosen"] == np.argmin(loss)
                    and type(run["warnings"]) is int and run["warnings"] >= 0,
                    f"Invalid tuning decision or warning count for {name} in {r}_{f}")
            warnings[family] += run["warnings"]
    return warnings


def _metrics(y, p, reported_slope):
    """Use tie-aware rank sums for AUC and precision at each distinct score for AP."""
    cases = y == 1
    n1 = int(cases.sum())
    auc = (rankdata(p)[cases].sum() - n1*(n1+1)/2) / (n1*(len(y)-n1))
    _, bin_id, n = np.unique(-p, return_inverse=True, return_counts=True)
    positives = np.bincount(bin_id, weights=y)
    ap = (positives @ (positives.cumsum() / n.cumsum())) / n1
    q = np.clip(p, 1e-8, 1-1e-8)
    loss = -np.where(cases, np.log(q), np.log1p(-q)).mean()
    # At the unpenalized joint calibration optimum both logistic scores vanish.
    # Verify the reported slope with an independently profiled intercept.
    x = logit(q)
    require(np.isfinite(reported_slope) and x[cases].min() < x[~cases].max()
            and x[cases].max() > x[~cases].min(), "Undefined finite calibration slope")
    z = reported_slope * x
    intercept = brentq(lambda a: expit(a + z).sum() - n1, -50-z.max(), 50-z.min())
    require(abs((expit(z+intercept)-y) @ (x-x.mean())) <= 1e-8 * len(y) * x.std(),
            "Calibration slope fails the likelihood score check")
    return np.mean((p-y)**2), auc, ap, loss, p.mean()


def _replay(meta, pred):
    metrics = _read(ROOT / "metrics.tsv").set_index(["repeat", "model"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([range(20), ALL])
    require(len(metrics) == len(expected) and expected.isin(metrics.index).all()
            and metrics.n.eq(len(meta)).all() and metrics.events.eq(meta.pcr.sum()).all(),
            "Wrong model, repeat or outcome count in metrics")
    y = meta.pcr.to_numpy(dtype=float)
    fields = [k for k in MEASURES if k != "calibration_slope"]
    for r, block in pred.groupby("repeat"):
        for name in ALL:
            row = metrics.loc[(r, name)]
            values = _metrics(y, block[name].to_numpy(dtype=float), row.calibration_slope)
            require(np.allclose(values, row[fields].to_numpy(dtype=float), rtol=0, atol=1e-11),
                    f"Prediction and metric mismatch for {name} in repeat {r}")
    return len(metrics)


def verify(meta, raw, w, splits):
    """Check identities, nesting, selection logs and held-out metrics without writing data."""
    require(len(ALL) == len(set(ALL)) == 89 and len(NEW) == len(set(NEW)) == 62
            and set(NEW) == set(ALL) - set(ARCHIVED), "Model roster mismatch")
    require(all(a.equals(b) for a, b in zip((meta, raw, w), load(), strict=True))
            and len(meta) == 955 and meta.pcr.sum() == 307 and meta.group.nunique() == 953,
            "Cohort, outcome, raw features or weights changed")
    assignments, archived = _archive()
    pred = _predictions(meta, archived)
    warnings = _history(meta, raw, w, splits, assignments, pred)
    return dict(participants=len(meta), events=int(meta.pcr.sum()), groups=int(meta.group.nunique()),
                repeats=20, outer_folds=len(splits), inner_folds=4*len(splits),
                model_histories=len(NEW)*len(splits), warnings_by_family=warnings,
                held_out_rows=len(pred), model_probabilities=len(ALL)*len(pred),
                archived_probabilities_matched=len(ARCHIVED)*len(pred),
                metric_rows_verified=_replay(meta, pred))
