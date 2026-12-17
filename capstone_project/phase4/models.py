"""Nested treatment-response models. All arrays use the caller's original row positions.

fit_fold has no path to source data or held-out response tables.
"""
from dataclasses import dataclass
import hashlib
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier


BINARY = ("hr", "her2", "mp")
TISSUE = ("proliferation", "immune", "fibroblast")
NO_LUM = ("proliferation", "immune", "no_lum")
VARIANTS = {
    "M1": (), "M2": TISSUE, "M3": TISSUE + ("nmf",), "fixed": TISSUE + ("fixed",),
    "M2_no_lum": NO_LUM, "M3_no_lum": NO_LUM + ("nmf",),
    # Phase 4B adds the six nonempty proper subsets of the M2 tissue scores.
    "A1": ("proliferation",), "A2": ("immune",), "A3": ("fibroblast",),
    "A4": ("proliferation", "immune"), "A5": ("proliferation", "fibroblast"),
    "A6": ("immune", "fibroblast"),
}
GRIDS = {
    "ridge": [{"C": c} for c in (0.01, 0.1, 1., 10.)],
    "xgb": [dict(max_depth=d, learning_rate=eta, n_estimators=n)
            for d, eta, n in product((1, 2), (0.05, 0.1), (60, 120))],
    "svm": [dict(C=c, gamma=g) for c, g in product((0.3, 1., 3.), (0.05, 0.2))],
}
SIGMOID_C = 1e6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(positions):
    return hashlib.sha256(np.asarray(positions, dtype="<i8").tobytes()).hexdigest()


def _indices(x, n):
    idx = np.asarray(x)
    _require(idx.ndim == 1 and len(idx) and np.issubdtype(idx.dtype, np.integer)
             and idx.min() >= 0 and idx.max() < n and len(np.unique(idx)) == len(idx),
             "Expected nonempty unique row positions in range")
    return idx.astype(np.intp, copy=False)


def _separate(train, test, codes):
    seen = np.zeros(len(codes), dtype=bool)
    seen[codes[train]] = True
    _require(not seen[codes[test]].any(), "Row or group leakage between partitions")


def _audit_pair(train, valid):
    return dict(n_train=len(train), n_valid=len(valid),
                train_sha256=_hash(train), valid_sha256=_hash(valid))


def _check_splits(train, splits, codes):
    n = len(codes)
    allowed = np.zeros(n, dtype=bool)
    allowed[train] = True
    seen = np.zeros(n, dtype=int)
    verified = []
    for tr, va in splits:
        tr, va = _indices(tr, n), _indices(va, n)
        _require(len(tr) + len(va) == len(train) and allowed[tr].all() and allowed[va].all(),
                 "Inner fold does not partition its training set")
        _separate(tr, va, codes)
        seen[va] += 1
        verified.append((tr, va))
    _require(np.array_equal(seen, allowed), "Validation rows must appear exactly once")
    return verified


def _classes(y, w):
    _require(np.isin(y, (0, 1)).all(), "Invalid training outcome")
    positive = float(w @ y)
    _require(0 < positive < w.sum(), "Training needs both classes at positive frequency")


def _moments(x, w):
    mean = (w @ x) / w.sum()
    deviations = x - mean
    sd = np.sqrt((w @ (deviations * deviations)) / w.sum())
    # A constant gene must not drive a score on out-of-support test values.
    zero = sd <= 64 * np.finfo(float).eps * np.maximum(1., np.abs(mean))
    return mean, np.where(zero, 0., sd)


def _zscore(x, mu, sd):
    return np.divide(x - mu, sd, out=np.zeros_like(x), where=sd > 0)


@dataclass
class _Input:
    clinical: np.ndarray
    expression: np.ndarray
    weights: np.ndarray
    genes: list
    scores: tuple
    names: list


def _design(raw, weights, variant):
    _require(isinstance(raw, pd.DataFrame) and raw.columns.is_unique and raw.index.is_unique
             and isinstance(weights, pd.DataFrame) and weights.columns.is_unique
             and weights.index.is_unique and not weights.index.hasnans,
             "Ambiguous input rows or feature labels")
    arms = [s for s in raw.columns if s.startswith("arm_")]
    clinical = [*BINARY, *arms]
    genes = weights.index.tolist()
    scores = VARIANTS[variant]
    _require(len(arms) in (0, 10) and len(genes) == 38
             and len(raw.columns) == len(clinical) + len(genes)
             and set(raw.columns) == set(clinical + genes), "Unexpected trial feature schema")
    _require(set(weights.columns) == {*TISSUE, "nmf", "fixed", "no_lum"}, "Unexpected score axes")
    matrix = raw.to_numpy(dtype=float, copy=False)
    clinical_x = matrix[:, raw.columns.get_indexer(clinical)]
    _require(np.isin(clinical_x, (0., 1.)).all() and (not arms or
             (clinical_x[:, len(BINARY):].sum(axis=1) == 1).all()), "Invalid trial encoding")
    frozen = weights.to_numpy(dtype=float, copy=False)[:, weights.columns.get_indexer(scores)]
    _require(np.isfinite(frozen).all() and (frozen >= 0).all()
             and np.allclose(frozen.sum(axis=0), 1., rtol=1e-8, atol=1e-10),
             "Invalid frozen panel weights")
    active = np.flatnonzero(frozen.sum(axis=1) > 0)
    columns = raw.columns.get_indexer(genes)[active]
    expr = matrix[:, columns]
    _require(np.isfinite(expr).all(), "Incomplete trial expression measurements")
    return _Input(clinical_x, expr, np.ascontiguousarray(frozen[active]),
                  [genes[i] for i in active], scores, clinical + list(scores))


def _params(names, mu, sd):
    return {name: dict(mean=float(m), sd=float(s))
            for name, m, s in zip(names, mu, sd, strict=True)}


def _transform(data, train, test, w, record=False):
    """Estimate each scaling step only on training rows with their frequencies."""
    train_c, test_c = data.clinical[train], data.clinical[test]
    if not data.scores:
        return train_c, test_c, {"genes": {}, "scores": {}}
    x, v = data.expression[train], data.expression[test]
    gene_mean, gene_sd = _moments(x, w)
    t = _zscore(x, gene_mean, gene_sd) @ data.weights
    u = _zscore(v, gene_mean, gene_sd) @ data.weights
    score_mean, score_sd = _moments(t, w)
    train_x = np.column_stack((train_c, _zscore(t, score_mean, score_sd)))
    test_x = np.column_stack((test_c, _zscore(u, score_mean, score_sd)))
    stats = {}
    if record:
        stats = {"genes": _params(data.genes, gene_mean, gene_sd),
                 "scores": _params(data.scores, score_mean, score_sd)}
    return train_x, test_x, stats


def _ridge(x, y, w, C):
    """Newton minimization of summed logistic loss with a free intercept."""
    n, p = x.shape
    z = np.empty((n, p + 1), dtype=float)
    z[:, 0], z[:, 1:] = 1., x
    size = w.sum()
    prior = (w @ y) / size
    b = np.zeros(p + 1)
    b[0] = np.log(prior / (1 - prior))
    penalty = np.full(p + 1, 1. / C)
    penalty[0] = 0.
    for step in range(60):
        eta = z @ b
        prob = expit(eta)
        gradient = z.T @ (w * (prob - y)) + penalty * b
        error = float(np.abs(gradient).max() / size)
        if error <= 1e-8:
            return b, step, error
        hessian = z.T @ (z * (w * prob * (1. - prob))[:, None])
        hessian.flat[::p + 2] += penalty
        direction = np.linalg.solve(hessian, gradient)
        # Penalize the same objective on every attempted step, including the intercept exemption.
        before = w @ (np.logaddexp(0., eta) - y * eta) + 0.5 * (penalty @ (b * b))
        decrease = gradient @ direction
        factor = 1.
        for _ in range(30):
            trial = b - factor * direction
            s = z @ trial
            after = w @ (np.logaddexp(0., s) - y * s) + 0.5 * (penalty @ (trial * trial))
            if after <= before - 1e-4 * factor * decrease + 1e-13 * (1. + abs(before)):
                b = trial
                break
            factor *= 0.5
        else:
            raise RuntimeError("Ridge line search failed")
    raise RuntimeError("Ridge gradient tolerance not reached")


def _sigmoid(margin, y, w):
    """Estimate a Platt-style logistic map and convert it back to original margin units."""
    mu, sd = _moments(margin[:, None], w)
    x = _zscore(margin[:, None], mu, sd)
    b, steps, error = _ridge(x, y, w, SIGMOID_C)
    slope = float(b[1] / sd[0]) if sd[0] > 0 else 0.
    return dict(intercept=float(b[0] - slope * mu[0]), slope=slope, C=SIGMOID_C,
                n=len(y), iterations=steps, gradient=error)


def _apply(margin, mapping):
    return expit(mapping["intercept"] + mapping["slope"] * margin)


@dataclass
class _Block:
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    valid: np.ndarray
    where: np.ndarray
    preprocessing: dict


def _block(data, y, w, train, valid, record=False):
    labels = y[train]
    freq = w[train]
    _classes(labels, freq)
    x, v, preprocess = _transform(data, train, valid, freq, record)
    return _Block(x, labels.astype(float), freq, v, valid, preprocess)


def _margin(block, family, params, seed, names=None):
    """Fit the learner and return only uncalibrated held-out decision scores."""
    x, y, w, v = block.x, block.y, block.w, block.valid
    details = {}
    if family == "ridge":
        b, steps, grad = _ridge(x, y, w, params["C"])
        result = b[0] + v @ b[1:]
        if names:
            details.update(coefficients=dict(zip(names, b[1:].tolist(), strict=True)),
                           intercept=float(b[0]), iterations=steps, gradient=grad)
    elif family == "svm":
        fit = SVC(kernel="rbf", **params, probability=False, random_state=seed).fit(x, y)
        _require(fit.fit_status_ == 0, "SVM solver failed")
        result = fit.decision_function(v)
        if names:
            details.update(support_by_class=fit.n_support_.tolist(), iterations=int(fit.n_iter_[0]),
                           intercept=float(fit.intercept_[0]))
    else:
        fit = XGBClassifier(objective="binary:logistic", eval_metric="logloss", device="cpu",
                            tree_method="hist", subsample=1., colsample_bytree=1.,
                            random_state=seed, n_jobs=1, reg_lambda=5., min_child_weight=10.,
                            importance_type="gain", **params).fit(x, y)
        result = fit.predict(v, output_margin=True).astype(float)
        if names:
            details["gain_importance"] = dict(zip(names, fit.feature_importances_.tolist(), strict=True))
    _require(np.isfinite(result).all(), "Nonfinite decision score")
    return result, details


def _calibration_blocks(data, y, codes, freq, train, seed):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    proposed = [(train[tr], train[va]) for tr, va in splitter.split(train, y[train], codes[train])]
    parts = _check_splits(train, proposed, codes)
    blocks = [_block(data, y, freq, tr, va) for tr, va in parts]
    return blocks, dict(seed=seed, splits=[_audit_pair(tr, va) for tr, va in parts])


def fit_fold(raw, y, groups, weights, train, test, inner, family, variant, seed,
             calibrate=True, multiplicity=None):
    """Estimate one outer split. The caller supplies absolute positional row indices.

    SVM returns sigmoid probabilities as the first output. For native-probability
    families the optional second output is a separate recalibration sensitivity.
    """
    _require(family in GRIDS and variant in VARIANTS, "Unknown family or variant")
    n = len(raw)
    train, test = _indices(train, n), _indices(test, n)
    y, groups = np.asarray(y), np.asarray(groups)
    _require(y.shape == groups.shape == (n,) and not pd.isna(groups).any()
             and all(str(v).strip() for v in groups), "Invalid outcome or group axis")
    codes = pd.factorize(groups, sort=False)[0]
    _separate(train, test, codes)
    parts = _check_splits(train, inner, codes)
    _require(len(parts) == 4, "Four inner folds required")
    _require(isinstance(seed, (int, np.integer)) and 0 <= seed < 2**32, "Invalid seed")
    seed = int(seed)
    if multiplicity is not None:
        freq = np.asarray(multiplicity)
        _require(family == "ridge" and not calibrate and freq.shape == (n,)
                 and np.issubdtype(freq.dtype, np.integer) and (freq >= 0).all(),
                 "Integer multiplicities require a native ridge fit")
        freq = freq.astype(float)
    else:
        freq = np.ones(n, dtype=float)
    _classes(y[train], freq[train])
    _require(freq[test].sum() > 0, "Empty effective assessment fold")
    data = _design(raw, weights, variant)
    candidates = GRIDS[family]
    # Allocate scored positions in the original coordinate system. Outer labels
    # are never indexed, including during final calibration and audit assembly.
    oof = np.full((len(candidates), n), np.nan)
    losses = np.zeros(len(candidates))
    audits = []
    split_logs, calibrations = [], []
    for params in candidates:
        audits.append({"params": params.copy(), "fold_losses": []})

    for fold, (tr, va) in enumerate(parts, 1):
        valid_weight = freq[va].sum()
        _require(valid_weight > 0, "Empty effective inner validation fold")
        base = _block(data, y, freq, tr, va)
        split_logs.append(_audit_pair(tr, va))
        if family == "svm":
            sub, audit = _calibration_blocks(data, y, codes, freq, tr, (seed + fold) % 2**32)
            calibrations.append(audit)
            audit["sigmoids"] = []
        for i, params in enumerate(candidates):
            raw_margin, _ = _margin(base, family, params, seed)
            oof[i, va] = raw_margin
            if family == "svm":
                cross = np.full(n, np.nan)
                for block in sub:
                    cross[block.where] = _margin(block, family, params, seed)[0]
                _require(np.isfinite(cross[tr]).all(), "Missing calibration margins")
                mapping = _sigmoid(cross[tr], base.y, base.w)
                audit["sigmoids"].append(mapping)
                p = _apply(raw_margin, mapping)
            else:
                p = expit(raw_margin)
            loss = freq[va] @ ((p - y[va]) ** 2)
            losses[i] += loss
            audits[i]["fold_losses"].append(float(loss / valid_weight))

    losses /= freq[train].sum()
    _require(np.isfinite(losses).all() and np.isfinite(oof[:, train]).all(),
             "Missing inner predictions")
    for row, score in zip(audits, losses, strict=True):
        row["brier"] = float(score)
    chosen = int(np.argmin(losses))
    params = candidates[chosen]
    final = _block(data, y, freq, train, test, record=True)
    margins, details = _margin(final, family, params, seed, data.names)
    mapping, calibrated = None, None
    if calibrate or family == "svm":
        mapping = _sigmoid(oof[chosen, train], final.y, final.w)
    if family == "svm":
        pred = _apply(margins, mapping)
    else:
        pred = expit(margins)
        if calibrate:
            calibrated = _apply(margins, mapping)
    info = dict(family=family, variant=variant, seed=seed, features=data.names,
                grid=audits, chosen=params.copy(), chosen_index=chosen,
                inner_brier=float(losses[chosen]), outer_split=_audit_pair(train, test),
                inner_splits=split_logs, calibration_splits=calibrations,
                calibration=mapping, preprocessing=final.preprocessing,
                train_frequency=int(freq[train].sum()), n_train_groups=len(np.unique(codes[train])),
                **details)
    return pred, calibrated, info
