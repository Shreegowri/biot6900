"""Aggregate clinical evaluation. The bootstrap here holds all learned predictions fixed."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

OUT = Path("work/phase4")
N_BOOT = 2000
SEED = 240416
EPS = 1e-8
FAMILIES = ("ridge", "xgb", "svm")
SUBGROUPS = ("subtype", "arm", "platform", "adjustment", "age", "race", "ethnicity", "menopausal_status")
MODELS = (
    "prevalence",
    *(f"{name}_M{i}" for name in FAMILIES for i in (1, 2, 3)),
    *(f"{name}_M{i}_cal" for name in ("ridge", "xgb") for i in (1, 2, 3)),
    "ridge_fixed", "ridge_M2_no_lum", "ridge_M3_no_lum",
)


def contrasts():
    """In Brier units return reference loss minus augmented loss."""
    pairs = [("prevalence", key) for key in MODELS[1:]]
    for family in FAMILIES:
        keys = [f"{family}_M{i}" for i in (1, 2, 3)]
        pairs.extend([(keys[0], keys[1]), (keys[1], keys[2]), (keys[0], keys[2])])
        if family != "svm":
            pairs.extend((name, name + "_cal") for name in keys)
            pairs.append((keys[1] + "_cal", keys[2] + "_cal"))
    pairs.extend([("ridge_M2", "ridge_fixed"), ("ridge_fixed", "ridge_M3"),
                  ("ridge_M2_no_lum", "ridge_M3_no_lum")])
    return pairs


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def validate(meta, predictions):
    _require(meta.columns.is_unique and predictions.columns.is_unique, "Repeated model or metadata column")
    _require({"group", "pcr", *SUBGROUPS}.issubset(meta.columns), "Missing evaluation metadata")
    _require({"patient_id", "repeat", "fold", *MODELS}.issubset(predictions.columns),
             "Missing prediction field")
    _require(meta.index.is_unique and len(meta) == 955, "Expected the locked 955-patient roster")
    for values in (meta.index, meta.group, predictions.patient_id):
        _require(all(isinstance(k, str) and k and k == k.strip() for k in values),
                 "Missing or invalid patient or group key")
    _require(set(meta.pcr) == {0, 1}, "Require binary pCR")
    _require(set(predictions["repeat"]) == {0, 1, 2}, "Unexpected validation repeats")
    _require(not predictions.duplicated(["repeat", "patient_id"]).any(), "Repeated out-of-fold patient")
    p = predictions.loc[:, list(MODELS)].to_numpy(dtype=float)
    _require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid held-out probability")
    patients = meta.sort_index()
    blocks = []
    for repeat in (0, 1, 2):
        block = predictions.loc[predictions["repeat"].eq(repeat)].set_index("patient_id")
        _require(set(block.index) == set(patients.index), "Prediction and patient keys differ")
        block = block.loc[patients.index]
        _require(set(block.fold) == set(range(5)), "Expected all five folds in each repeat")
        _require(block.fold.groupby(patients.group, observed=True).nunique().eq(1).all(),
                 "Similarity group spans test folds")
        for fold in range(5):
            test = block.fold.eq(fold)
            expected = patients.pcr.loc[~test].mean()
            _require(np.allclose(block.loc[test, "prevalence"].astype(float), expected, rtol=1e-8, atol=1e-8),
                     "Baseline differs from outer training prevalence")
        blocks.append(block)
    return patients, blocks


def cluster_weights(groups, n_boot=N_BOOT, seed=SEED):
    """Each row records multiplicities per patient, shared across all contrasts."""
    codes, keys = pd.factorize(np.asarray(groups), sort=True)
    _require((codes >= 0).all() and len(keys) > 0 and n_boot > 0, "Missing resampling group")
    rng = np.random.default_rng(seed)
    sampled = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=n_boot)
    return sampled[:, codes].astype(np.float64)


def interval(values):
    if values is None:
        return np.nan, np.nan
    arr = np.asarray(values)
    good = np.isfinite(arr)
    if not len(arr) or good.sum() < 0.95 * len(arr):
        return np.nan, np.nan
    return tuple(np.quantile(arr[good], [0.025, 0.975]))


def _mean_draws(weights, values):
    denominator = weights.sum(axis=1)
    out = np.full(len(denominator), np.nan)
    return np.divide(weights @ values, denominator, out=out, where=denominator > 0)


def _weighted_ranks(y, probability, weights):
    """Tie-aware AUC and average precision on each row of patient weights."""
    order = np.argsort(-probability, kind="stable")
    breaks = np.r_[0, np.flatnonzero(np.diff(probability[order])) + 1]
    y_desc = y[order]
    auc, ap = np.full(len(weights), np.nan), np.full(len(weights), np.nan)
    for start in range(0, len(weights), 128):
        rows = slice(start, start + 128)
        w = weights[rows][:, order]
        pos = np.add.reduceat(w * y_desc, breaks, axis=1)
        neg = np.add.reduceat(w * (1 - y_desc), breaks, axis=1)
        tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
        p, n = tp[:, -1], fp[:, -1]
        valid = (p > 0) & (n > 0)
        # Each negative contributes positives with strictly higher risk and half the tied positives.
        numerator = np.sum(neg * (tp - 0.5 * pos), axis=1)
        np.divide(numerator, p * n, where=valid, out=auc[rows])
        precision = np.divide(tp, tp + fp, where=tp + fp > 0, out=np.zeros_like(tp, dtype=float))
        np.divide((pos * precision).sum(axis=1), p, where=valid, out=ap[rows])
    return auc, ap


def calibration_coefficients(y, probability, baseline=False):
    """Offset intercept and independent free-slope logistic calibration fit.

    Solve the intercept score for each proposed slope, then the profiled
    slope score. Separated or constant predictions have no finite joint fit.
    """
    x = logit(np.clip(probability, EPS, 1 - EPS))
    cases = y == 1
    events = int(cases.sum())
    if not (0 < events < len(y)):
        return np.nan, np.nan, np.nan

    def intercept(z):
        return brentq(lambda a: expit(a + z).sum() - events, -50 - z.max(), 50 - z.min())

    offset = intercept(x)
    if (baseline or x[cases].min() >= x[~cases].max() or x[~cases].min() >= x[cases].max()):
        return offset, np.nan, np.nan
    mean, std = x.mean(), x.std()
    z = (x - mean) / std

    def gradient(slope):
        eta = slope * z
        return (expit(eta + intercept(eta)) - y) @ z

    bound = 1.0
    for _ in range(20):
        if gradient(-bound) <= 0 <= gradient(bound):
            slope = brentq(gradient, -bound, bound)
            return offset, slope / std, intercept(slope * z) - mean * slope / std
        bound *= 2
    return offset, np.nan, np.nan


def _bins(key, repeat, y, p, weights):
    labels = np.ceil(10 * rankdata(p, method="average") / len(p)).astype(int)
    for b in np.unique(labels):
        take = labels == b
        lo, hi = interval(_mean_draws(weights[:, take], y[take]) if weights is not None else None)
        yield dict(repeat=repeat, model=key, bin=b, n=int(take.sum()), events=int(y[take].sum()),
                   mean_prediction=p[take].mean(), event_rate=y[take].mean(),
                   event_rate_lo=lo, event_rate_hi=hi)


def evaluate_repeat(meta, predictions, repeat, weights):
    y = meta.pcr.to_numpy(dtype=float)
    info = dict(repeat=repeat, n=len(y), events=int(y.sum()), groups=meta.group.nunique())
    rows, bins, paired = {}, [], []
    losses, ranks = {}, {}
    probabilities = predictions.loc[:, list(MODELS)].to_numpy(dtype=float)
    errors = probabilities - y[:, None]
    brier = errors ** 2
    if weights is not None:
        norm = weights / weights.sum(axis=1, keepdims=True)
        draws = norm @ brier
        gaps = norm @ errors
    for j, model in enumerate(MODELS):
        p = probabilities[:, j]
        clipped = np.clip(p, EPS, 1 - EPS)
        offset, slope, joint = calibration_coefficients(y, p, baseline=model == "prevalence")
        row = dict(**info, model=model, event_rate=y.mean(), mean_prediction=p.mean(),
                   brier=brier[:, j].mean(), calibration_gap=errors[:, j].mean(),
                   log_loss=-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)),
                   calibration_intercept=offset, calibration_slope=slope, joint_intercept=joint)
        point = _weighted_ranks(y, p, np.ones((1, len(y))))
        row["roc_auc"], row["average_precision"] = point[0][0], point[1][0]
        roc, ap = _weighted_ranks(y, p, weights) if weights is not None else (None, None)
        losses[model] = draws[:, j] if weights is not None else None
        ranks[model] = roc, ap
        for key, values in (("brier", losses[model]), ("roc_auc", roc), ("average_precision", ap),
                            ("calibration_gap", gaps[:, j] if weights is not None else None)):
            row[key + "_lo"], row[key + "_hi"] = interval(values)
        rows[model] = row
        bins.extend(_bins(model, repeat, y, p, weights))
    for a, b in contrasts():
        item = dict(**info, reference=a, augmented=b)
        for key, adraw, bdraw, sign in (("brier", losses[a], losses[b], 1),
                                        ("roc_auc", ranks[a][0], ranks[b][0], -1),
                                        ("average_precision", ranks[a][1], ranks[b][1], -1)):
            col = "delta_" + key
            item[col] = sign * (rows[a][key] - rows[b][key])
            lo, hi = interval(sign * (adraw - bdraw) if weights is not None else None)
            item[col + "_lo"], item[col + "_hi"] = lo, hi
        paired.append(item)
    return list(rows.values()), paired, bins


def subgroup_labels(meta, key):
    if key == "age":
        age = pd.to_numeric(meta.age, errors="raise")
        _require((age.isna() | age.between(0, 120)).all(), "Invalid age")
        age_group = pd.cut(age, [-np.inf, 40, 50, 60, np.inf], labels=["<40", "40-49", "50-59", "60+"],
                           right=False)
        return age_group.astype("string").fillna("[missing]")
    source = meta[key].astype("string").str.strip()
    missing = source.isna() | source.isin(["", "NA", "NULL"])
    return source.mask(missing, "[missing]")


def subgroup_rows(meta, predictions, weights):
    """Recompute paired errors in each stratum using the same group draws as the full cohort."""
    rows = []
    for key in SUBGROUPS:
        labels = subgroup_labels(meta, key)
        for level in sorted(labels.unique()):
            take = labels.eq(level).to_numpy(dtype=bool)
            y = meta.pcr.to_numpy(dtype=float)[take]
            n, events = len(y), int(y.sum())
            group_count = meta.group[take].nunique()
            sparse = n < 30 or min(events, n - events) < 10
            info = dict(repeat=0, variable=key, level=level, n=n, events=events, groups=group_count,
                        sparse=sparse, event_rate=y.mean())
            if not sparse:
                w = weights[:, take]
                a = predictions.ridge_M2.to_numpy(dtype=float)[take] - y
                b = predictions.ridge_M3.to_numpy(dtype=float)[take] - y
                paired = a**2 - b**2
                info["delta_brier"] = paired.mean()
                info["delta_brier_lo"], info["delta_brier_hi"] = interval(_mean_draws(w, paired))
            for model in ("ridge_M2", "ridge_M3"):
                item = dict(**info, model=model)
                if not sparse:
                    p = predictions[model].to_numpy(dtype=float)[take]
                    item["mean_prediction"] = p.mean()
                    for column, values in (("brier", (p - y)**2), ("calibration_gap", p - y)):
                        item[column] = values.mean()
                        item[column + "_lo"], item[column + "_hi"] = interval(_mean_draws(w, values))
                rows.append(item)
    return rows


def aggregate(meta, predictions, n_boot=N_BOOT):
    """Aggregate only. The caller supplies the independently locked roster and held-out probabilities."""
    patients, blocks = validate(meta, predictions)
    weights = cluster_weights(patients.group, n_boot=n_boot)
    metrics, pairs, bins = [], [], []
    with threadpool_limits(limits=1):
        for repeat, block in enumerate(blocks):
            measures, changes, calibration = evaluate_repeat(patients, block, repeat,
                                                             weights if repeat == 0 else None)
            metrics.extend(measures)
            pairs.extend(changes)
            bins.extend(calibration)
        subgroups = subgroup_rows(patients, blocks[0], weights)
    return {name: pd.DataFrame(rows) for name, rows in (("metrics", metrics), ("contrasts", pairs),
            ("calibration", bins), ("subgroups", subgroups))}


def evaluate(meta, predictions):
    """Write only aggregate evaluation tables. Return tables for downstream checks."""
    results = aggregate(meta, predictions)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(OUT / f"{name}.tsv", sep="\t", index=False, lineterminator="\n", float_format="%.12g")
    return results
