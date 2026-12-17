"""Paired exploration on held-out probabilities, conditional on the existing 20 partitions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from phase4.evaluate import calibration_coefficients
from phase4c.spec import ALL, FAMILIES, OLD, PAIRS, ROOT

METRICS = ("brier", "roc_auc", "average_precision", "log_loss", "calibration_slope", "mean_prediction")
ADDITIONAL = (
    ("M2", "genes"), ("M2", "fixed"), ("M2", "uniform"),
    ("M3", "genes"), ("M3", "uniform"), ("M3", "fixed"),
    ("M1", "M2"), ("R", "genesOnly"),
)
ARCHIVE = Path("evidence/phase4b/metrics.tsv")
REPEATS = 20
EPS = 1e-8


def _validate(meta, predictions):
    if (len(meta) != 955 or not meta.index.is_unique or meta.index.hasnans
            or not all(isinstance(k, str) and k.strip() == k and k for k in meta.index)
            or not meta.pcr.isin([0, 1]).all() or meta.pcr.sum() != 307):
        raise ValueError("Expected the original 955 patients and 307 pCR events")
    if (not predictions.columns.is_unique
            or set(predictions) != {"repeat", "fold", "patient_id", *ALL}
            or len(predictions) != REPEATS * len(meta)
            or set(predictions.repeat) != set(range(REPEATS))
            or predictions.duplicated(["repeat", "patient_id"]).any()
            or set(predictions.patient_id) != set(meta.index)):
        raise ValueError("Incomplete or ambiguous model, patient or repeat axis")
    if (not predictions.fold.isin(range(5)).all()
            or not predictions.groupby("repeat").fold.nunique().eq(5).all()):
        raise ValueError("Expected five outer folds per repeat")
    if "group" in meta:
        groups = predictions.patient_id.map(meta.group)
        if groups.isna().any() or predictions.groupby(["repeat", groups]).fold.nunique().ne(1).any():
            raise ValueError("Inconsistent group assignment")
    p = predictions[list(ALL)].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid held-out probabilities")


def _metrics(meta, predictions, names=ALL):
    """Score each patient exactly once per repeat, pooling the five held-out folds."""
    for repeat, frame in predictions.groupby("repeat", sort=True):
        y = meta.pcr.loc[frame.patient_id].to_numpy(dtype=np.int64)
        for model in names:
            p = frame[model].to_numpy(dtype=float)
            bounded = np.clip(p, EPS, 1 - EPS)
            _, slope, _ = calibration_coefficients(y, bounded)
            yield dict(repeat=repeat, model=model, n=len(y), events=int(y.sum()),
                       brier=brier_score_loss(y, p), roc_auc=roc_auc_score(y, p),
                       average_precision=average_precision_score(y, p),
                       log_loss=log_loss(y, bounded), calibration_slope=slope,
                       mean_prediction=p.mean())


def _verify_archived(metrics):
    """Require agreement for all 540 prior model-repeat estimates before writing outputs."""
    ref = pd.read_csv(ARCHIVE, sep="\t", float_precision="round_trip")
    fields = ["n", "events", *METRICS]

    def old_only(frame):
        return (frame.loc[frame.model.isin(OLD)].set_index(["model", "repeat"], verify_integrity=True)
                .sort_index().loc[:, fields])

    before, now = old_only(ref), old_only(metrics)
    if len(before) != len(OLD) * REPEATS or not now.index.equals(before.index):
        raise ValueError("Missing or changed archived model-repeat keys")
    np.testing.assert_allclose(now.to_numpy(), before.to_numpy(), rtol=0, atol=1e-10,
                               equal_nan=True, err_msg="Archived Phase 4B metrics disagree")


def _summary(metrics):
    groups = metrics.groupby("model")[list(METRICS)]
    means = groups.mean()
    sds = groups.std(ddof=1).add_suffix("_sd")
    # A missing calibration slope (e.g. a constant predictor) is not a zero slope.
    return means.join(sds).loc[list(ALL)].reset_index()


def _effects(metrics):
    """Use paired differences on identical repeats. Positive always favors the second model."""
    wide = metrics.pivot(index="repeat", columns="model", values=list(METRICS))
    if len(wide) != REPEATS:
        raise ValueError("Missing repeats")
    for family in FAMILIES:
        pairs = [*PAIRS, *ADDITIONAL]
        if family == "ridge":
            pairs.append(("M3", "products"))
        for reference, augmented in pairs:
            base, added = f"{family}_{reference}", f"{family}_{augmented}"
            row = dict(family=family, reference=reference, augmented=augmented, n_repeats=len(wide))
            for metric, label, suffix, direction in (
                ("roc_auc", "auc", "change", 1),
                ("brier", "brier", "gain", -1),
                ("average_precision", "ap", "change", 1),
                ("log_loss", "log_loss", "gain", -1),
            ):
                delta = direction * (wide[metric, added] - wide[metric, base])
                if not np.isfinite(delta).all():
                    raise ValueError("Incomplete paired comparison")
                row[f"mean_{label}_{suffix}"] = delta.mean()
                row[f"{label}_improved"] = int(delta.gt(0).sum())
                row[f"{label}_{suffix}_sd"] = delta.std(ddof=1)
            yield row


def evaluate(meta):
    """Read the saved prediction file, verify prior results and write aggregate tables."""
    predictions = pd.read_csv(ROOT / "predictions.tsv", sep="\t", dtype={"patient_id": str},
                              float_precision="round_trip")
    _validate(meta, predictions)
    metrics = pd.DataFrame(_metrics(meta, predictions))
    _verify_archived(metrics)
    summary = _summary(metrics)
    effects = pd.DataFrame(_effects(metrics))
    if (len(metrics) != REPEATS * len(ALL) or len(summary) != len(ALL) or len(effects) != 65
            or effects.duplicated(["family", "reference", "augmented"]).any()):
        raise ValueError("Incomplete extension outputs")
    for name, frame in [("metrics", metrics), ("summary", summary), ("effects", effects)]:
        frame.to_csv(ROOT / f"{name}.tsv", sep="\t", index=False, lineterminator="\n",
                     float_format="%.17g")
    return metrics, summary, effects
