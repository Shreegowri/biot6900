"""Replay nested validation outputs. Release only model-level and receptor-subtype summaries."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit.atlas import require
from audit.snapshot import fingerprint
from phase4.features import load
from phase4c.verify import _metrics, _pair
from phase4e.clinical import MODELS, OUT, GRID, ALPHA

PUBLIC = Path("evidence/phase4e")
KEYS = ["repeat", "fold", "patient_id"]
FIELDS = ["brier", "roc_auc", "average_precision", "log_loss", "mean_prediction"]
PAIRS = (("CPI", "base"), ("base", "test"), ("base", "raw"))


def read(path):
    return pd.read_csv(path, sep="\t", dtype={"patient_id": str, "group": str},
                       float_precision="round_trip")


def verify_splits(meta, pred):
    lock = json.loads(Path("evidence/phase4b/fingerprints.json").read_text(encoding="utf8"))
    require(fingerprint(OUT/"splits.tsv") == lock["splits.tsv"], "Grouped design differs")
    manifest = read(OUT/"splits.tsv")
    history = json.loads((OUT/"history.json").read_text(encoding="utf8"))
    require(len(meta) == 955 and meta.index.is_unique and meta.group.nunique() == 953
            and meta.pcr.sum() == 307 and set(meta.pcr) == {0, 1}
            and len(history) == 100 and len(pred) == 19100 and len(MODELS) == 31
            and set(pred) == {*KEYS, *MODELS}
            and np.array_equal(pred.patient_id, np.tile(meta.index, 20))
            and np.array_equal(pred["repeat"], np.repeat(np.arange(20), len(meta))),
            "Cohort, model or repeat roster mismatch")
    require(pred[KEYS].equals(manifest.loc[manifest.inner.eq(-1), KEYS].sort_values(
            ["repeat", "patient_id"]).reset_index(drop=True)), "Unexpected held-out assignment")
    p = pred[list(MODELS)].to_numpy(dtype=float)
    require(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Invalid probability")
    groups = meta.group.to_numpy()
    for (r, f), block in manifest.groupby(["repeat", "fold"]):
        require(np.array_equal(block.patient_id, meta.index) and np.array_equal(block.group, groups),
                "Incorrect identity or group in split manifest")
        labels = block.inner.to_numpy()
        run = history[f"{r}_{f}"]
        def digest(j):
            tr = np.flatnonzero((labels >= 0) & (labels != j))
            va = np.flatnonzero(labels == j)
            return _pair(tr, va, tr, va, groups)
        require(run["seed"] == block.seed.iat[0] and run["outer"] == digest(-1)
                and run["inner"] == [digest(i) for i in range(4)]
                and set(run["fits"]) == set(MODELS), "Split trace mismatch")
        for name, fit in run["fits"].items():
            if name.startswith("ridge_"):
                loss = np.asarray(fit["inner_brier"])
                require(loss.shape == (len(GRID),) and np.isfinite(loss).all()
                        and loss.min() >= 0 and loss.max() <= 1
                        and fit["chosen"] == GRID[loss.argmin()], "Invalid ridge selection")
            else:
                require(fit["alpha"] == ALPHA and fit["warnings"] >= 0, "Changed NN policy")
    prior = Path("work/phase4c/predictions.tsv")
    if prior.is_file():
        lock = json.loads(Path("evidence/phase4c/fingerprints.json").read_text(encoding="utf8"))
        require(fingerprint(prior) == lock[prior.name], "Changed Phase 4C archive")
        old = read(prior)
        require(old[KEYS].equals(pred[KEYS]), "Prediction keys differ from Phase 4C")
        # Phase 4B comparators were originally archived to 15 significant digits.
        np.testing.assert_allclose(pred[["ridge_M1", "ridge_CPI"]], old[["ridge_M1", "ridge_A4"]],
                                   rtol=0, atol=1e-12)
        print("Verified both archived ridge comparators and 19,100 paired assessments.")
    else:
        print("Prior local predictions unavailable. Checked archived split fingerprint only.")


def replay(y, pred):
    metrics = read(OUT/"metrics.tsv").set_index(["model", "repeat"], verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_product([list(MODELS), range(20)])
    require(len(metrics) == 620 and expected.isin(metrics.index).all()
            and metrics.n.eq(len(y)).all() and metrics.events.eq(y.sum()).all(),
            "Wrong metric keys or counts")
    for r, frame in pred.groupby("repeat"):
        for model in MODELS:
            row = metrics.loc[(model, r)]
            check = _metrics(y, frame[model].to_numpy(), row.calibration_slope)
            np.testing.assert_allclose(check, row[FIELDS].to_numpy(float), atol=1e-11, rtol=0)
    summary = read(OUT/"summary.tsv").set_index("model", verify_integrity=True)
    require(set(summary.index) == set(MODELS), "Summary coverage changed")
    for model in MODELS:
        fields = FIELDS + ["calibration_slope"]
        values = metrics.loc[model, fields].to_numpy(dtype=float)
        for suffix, expected in [("", values.mean(0)), ("_sd", values.std(0, ddof=1))]:
            observed = summary.loc[model, [k+suffix for k in fields]].to_numpy(float)
            np.testing.assert_allclose(observed, expected, atol=1e-11, rtol=0)
    return metrics


def paired(metrics):
    """Positive differences favor the second configuration. Split SD is descriptive."""
    for family in ("ridge", "nn"):
        for base, test in PAIRS:
            left, right = [metrics.loc[family+"_"+k] for k in (base, test)]
            row = dict(family=family, reference=base, augmented=test, repeats=len(left))
            for field, label, sign in [("brier", "brier_gain", -1), ("roc_auc", "auc_change", 1)]:
                change = sign * (right[field] - left[field]).to_numpy()
                row[label] = change.mean()
                row[label+"_sd"] = change.std(ddof=1)
                row[label+"_positive"] = int((change > 0).sum())
            yield row


def subtypes(meta, pred):
    """Calibration-in-the-large as mean predicted minus observed probability, by subtype."""
    require(meta.subtype.nunique() == 4 and meta.subtype.notna().all(), "Unexpected subtype support")
    for label, block in meta.groupby("subtype", observed=True):
        require(len(block) >= 30 and block.pcr.nunique() == 2, "Sparse receptor subtype")
        idx = meta.index.get_indexer(block.index)
        y = block.pcr.to_numpy()
        for model in ("ridge_base", "ridge_test"):
            p = pred[model].to_numpy().reshape(20, len(meta))[:, idx]
            gap = p.mean(axis=1)-y.mean()
            brier = ((p-y)**2).mean(axis=1)
            yield dict(subtype=label, model=model, n=len(y), events=int(y.sum()), repeats=20,
                       observed=y.mean(), mean_prediction=p.mean(), calibration_gap=gap.mean(),
                       calibration_gap_sd=gap.std(ddof=1), brier=brier.mean(), brier_sd=brier.std(ddof=1))


def main(release=False):
    meta, _, _ = load()
    pred = read(OUT/"predictions.tsv")
    verify_splits(meta, pred)
    metrics = replay(meta.pcr.to_numpy(float), pred)
    print("Verified 620 model-repeat metrics and 31 summaries.")
    for name, rows in [("paired", paired(metrics)), ("subtypes", subtypes(meta, pred))]:
        frame = pd.DataFrame(rows)
        require(np.isfinite(frame.select_dtypes("number")).all().all(), "Undefined aggregate")
        path = OUT/(name+".tsv")
        frame.to_csv(path, sep="\t", index=False, float_format="%.17g", lineterminator="\n")
        print(frame.round(6).to_string(index=False))
        if release:
            PUBLIC.mkdir(exist_ok=True, parents=True)
            (PUBLIC/path.name).write_bytes(path.read_bytes())
        elif (PUBLIC/path.name).is_file():
            require(fingerprint(path) == fingerprint(PUBLIC/path.name), "Aggregate replay differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Publish both verified aggregate tables")
    main(parser.parse_args().release)
