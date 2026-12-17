"""Repeated, group-disjoint I-SPY2 validation. No estimation or predictor selection."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit.atlas import require
from phase4.design import SEEDS as ORIGINAL, parts

SEEDS = (*ORIGINAL, *range(40471, 42072, 100))
FAMILIES = ("ridge", "xgb", "svm")
VARIANTS = ("M1", "M2", "M3", "A1", "A2", "A3", "A4", "A5", "A6")
MODELS = tuple(f+"_"+v for f in FAMILIES for v in VARIANTS)
OUT = Path("work/phase4b")
TISSUE = ["proliferation", "immune", "fibroblast"]
SCORES = {
    "M1": [], "M2": TISSUE, "M3": [*TISSUE, "nmf"],
    "A1": ["proliferation"], "A2": ["immune"], "A3": ["fibroblast"],
    "A4": ["proliferation", "immune"], "A5": ["proliferation", "fibroblast"],
    "A6": ["immune", "fibroblast"],
}


def _check_cohort(meta):
    require(len(meta) == 955 and meta.index.name == "patient_id" and meta.index.is_unique
            and meta.index.is_monotonic_increasing and meta.index.inferred_type == "string"
            and meta.pcr.isin([0, 1]).all() and meta.pcr.sum() == 307
            and meta.group.notna().all() and meta.group.nunique() == 953
            and meta.group.value_counts().value_counts().to_dict() == {1: 951, 2: 2},
            "Expected the frozen cohort, groups and patient order")
    require(len(SEEDS) == len(set(SEEDS)) == 20 and SEEDS[:3] == (40171, 40223, 40357),
            "Unexpected validation seeds")


def _support(meta, train, valid):
    for block in (train, valid):
        v = meta.iloc[block]
        require((v.arm.nunique(), v.subtype.nunique(), v.platform.nunique()) == (10, 4, 2)
                and v.pcr.nunique() == 2, "Missing treatment, receptor, platform or outcome support")
    # Both outer and inner validation sizes are close to 955 / 5.
    require(180 <= len(valid) <= 202 and abs(meta.pcr.iloc[valid].mean()-meta.pcr.mean()) <= .05,
            "Unexpected validation size or class imbalance")


def design(meta):
    """Reproduce Phase 4 split positions and generate 17 additional repeats."""
    _check_cohort(meta)
    positions = np.arange(len(meta))
    result, assignments = [], set()
    for rep, seed in enumerate(SEEDS):
        outer = parts(meta, positions, 5, seed)
        # Treat a permutation of fold labels as the same partition.
        assignments.add(tuple(sorted(tuple(test) for _, test in outer)))
        for fold, (train, test) in enumerate(outer):
            key = seed*100 + fold*10
            inner = parts(meta, train, 4, key + 1)
            for a, b in [(train, test), *inner]:
                _support(meta, a, b)
            result.append((rep, fold, key, train, test, inner))
    require(len(result) == 100 and len(assignments) == 20, "Repeated or missing outer partition")
    return result


def _manifests(meta, splits):
    rows, details = [], []
    for rep, fold, key, tr, te, inner in splits:
        labels = np.full(len(meta), -1, int)
        for j, (_, v) in enumerate(inner):
            labels[v] = j
        require(np.array_equal(np.where(labels == -1)[0], te), "Unexpected outer test membership")
        rows.append(pd.DataFrame(dict(patient_id=meta.index, group=meta.group.to_numpy(),
                    repeat=rep, fold=fold, inner=labels, seed=key)))
        for inner_id, (train, test) in enumerate([(tr, te), *inner], start=-1):
            v = meta.iloc[test]
            details.append(dict(repeat=rep, fold=fold, inner=inner_id, seed=key, n_train=len(train),
                train_pcr=int(meta.pcr.iloc[train].sum()), n_eval=len(v), eval_pcr=int(v.pcr.sum()),
                eval_arms=v.arm.nunique(), min_arm_n=int(v.arm.value_counts().min()),
                eval_subtypes=v.subtype.nunique(), eval_platforms=v.platform.nunique(),
                eval_groups=v.group.nunique()))
    return {"splits.tsv": pd.concat(rows, ignore_index=True), "folds.tsv": pd.DataFrame(details)}


def _check_legacy(tables):
    """Use the committed fingerprints, without requiring prior patient-level predictions."""
    reference = json.loads(Path("evidence/phase4/fingerprints.json").read_text(encoding="utf8"))
    for name, df in tables.items():
        prior = df.loc[df["repeat"] < 3]
        text = prior.to_csv(sep="\t", index=False, lineterminator="\n")
        require({"data_lines": len(prior), "sha256": hashlib.sha256(text.encode()).hexdigest()}
                == reference[name], "Changed original Phase 4 assignments in "+name)


def prepare(meta, out=OUT):
    """Validate the complete design, save local manifests and return the validated tuples."""
    splits = design(meta)
    tables = _manifests(meta, splits)
    _check_legacy(tables)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out/name, sep="\t", index=False, lineterminator="\n")
    return splits


def _blocks(meta, predictions):
    cols = ["prevalence", *MODELS]
    require(predictions.columns.is_unique and set(predictions) == {"patient_id", "repeat", "fold", *cols}
            and len(predictions) == len(meta)*len(SEEDS)
            and set(predictions["repeat"]) == set(range(len(SEEDS)))
            and set(predictions.fold) == set(range(5))
            and not predictions.duplicated(["repeat", "patient_id"]).any(),
            "Missing model, repeat, fold or patient prediction")
    p = predictions[cols].to_numpy(dtype=float)
    require(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Invalid probabilities")
    blocks = {}
    for rep, frame in predictions.groupby("repeat"):
        require(set(frame.patient_id) == set(meta.index), "Unexpected patient ID")
        blocks[rep] = frame.set_index("patient_id").loc[meta.index]
    return blocks


def _pair(train, held):
    def digest(ids):
        return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    return dict(n_train=len(train), n_valid=len(held),
                train_sha256=digest(train), valid_sha256=digest(held))


def _calibration(meta, codes, inner, key):
    """Rebuild the three-way cross-fitting positions once per inner split, for all variants."""
    from sklearn.model_selection import StratifiedGroupKFold
    from phase4.design import check
    y = meta.pcr.to_numpy()
    expected = []
    for j, (train, _) in enumerate(inner, 1):
        seed = (key + j) % 2**32
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        pairs = [(train[t], train[h]) for t, h in cv.split(train, y[train], codes[train])]
        for tr, va in pairs:
            check(meta, tr, va, train)
        require(np.array_equal(np.sort(np.concatenate([h for _, h in pairs])), np.sort(train)),
                "Missing or repeated calibration holdout")
        expected.append((seed, [_pair(*p) for p in pairs], len(train)))
    return expected


def _sigmoid(params, n):
    require(params is not None and params["n"] == n and params["C"] == 1e6
            and np.isfinite([params["intercept"], params["slope"]]).all(),
            "Unexpected SVM calibration mapping or sample size")


def _check_calibration(run, expected, n):
    entries = run["calibration_splits"]
    if run["family"] != "svm":
        require(entries == [] and run["calibration"] is None, "Unexpected extra calibration")
        return
    _sigmoid(run["calibration"], n)
    require(len(entries) == len(expected) == 4, "Incomplete SVM tuning calibration")
    for entry, (seed, splits, count) in zip(entries, expected, strict=True):
        require(entry["seed"] == seed and entry["splits"] == splits
                and len(entry["sigmoids"]) == len(run["grid"]), "SVM calibration split mismatch")
        for params in entry["sigmoids"]:
            _sigmoid(params, count)


def _check_tuning(run, grid, sizes):
    logged = run["grid"]
    require([trial["params"] for trial in logged] == grid, "Incorrect tuning grid or order")
    losses = np.asarray([trial["fold_losses"] for trial in logged], dtype=float)
    means = np.asarray([trial["brier"] for trial in logged], dtype=float)
    require(losses.shape == (len(grid), 4) and np.isfinite(losses).all()
            and losses.min() >= 0 and losses.max() <= 1
            and np.allclose(losses @ sizes / sum(sizes), means, rtol=0, atol=1e-12),
            "Invalid fold losses or pooled tuning errors")
    j = int(np.argmin(means))
    require(run["chosen_index"] == j and run["chosen"] == grid[j]
            and abs(run["inner_brier"]-means[j]) <= 1e-12, "Tuning decision mismatch")


def _reference(raw, weights, tr, te):
    """Independent training summaries and held-out features, without estimating a model."""
    genes = raw.loc[:, weights.index].to_numpy()
    m, s = genes[tr].mean(axis=0), genes[tr].std(axis=0)
    require(np.all(s > 0), "Unexpected constant trial gene")
    scores = ((genes-m)/s) @ weights.to_numpy()
    mu, sd = scores[tr].mean(axis=0), scores[tr].std(axis=0)
    require(np.all(sd > 0), "Unexpected constant trial score")
    held = raw.iloc[te, :13].copy()
    held[weights.columns] = (scores[te]-mu)/sd
    moments = {"genes": dict(zip(weights.index, zip(m, s))),
               "scores": dict(zip(weights.columns, zip(mu, sd)))}
    active = {}
    for variant, names in SCORES.items():
        symbols = weights.index[weights[names].gt(0).any(axis=1)].tolist()
        active[variant] = {"genes": symbols, "scores": names}
    return held, moments, active


def _check_features(run, held, moments, active, prediction):
    """Check each logged scaler and reconstruct ridge output from coefficients alone."""
    from scipy.special import expit
    fields = active[run["variant"]]
    expected = [*held.columns[:13], *fields["scores"]]
    require(run["features"] == expected and set(run["preprocessing"]) == set(fields),
            "Unexpected predictors")
    for stage, names in fields.items():
        logged = run["preprocessing"][stage]
        require(set(logged) == set(names), "Unexpected scaling features")
        if names:
            observed = [[logged[k]["mean"], logged[k]["sd"]] for k in names]
            target = [moments[stage][k] for k in names]
            require(np.allclose(observed, target, atol=1e-10, rtol=0), "Training moments differ")
    if run["family"] == "ridge":
        require(set(run["coefficients"]) == set(expected), "Ridge coefficient labels differ")
        beta = np.array([run["coefficients"][k] for k in expected])
        probability = expit(held[expected].to_numpy() @ beta + run["intercept"])
        require(np.allclose(probability, prediction, atol=1e-10, rtol=0), "Wrong held-out ridge output")


def _check_membership(model, run, seed, n_groups, outer, inner):
    family, variant = model.split("_")
    require(run["family"] == family and run["variant"] == variant and run["seed"] == seed
            and run["masked_test_count"] == outer["n_valid"] and run["train_frequency"] == outer["n_train"]
            and run["n_train_groups"] == n_groups, "Model, seed, mask or training count mismatch")
    require(run["outer_split"] == outer and run["inner_splits"] == inner,
            "Incorrect training, tuning or held-out positions")


def verify(meta, predictions, history):
    """Reconstruct memberships, verify training traces and return aggregate check counts."""
    from phase4.features import load
    from phase4.models import GRIDS
    reference, raw, weights = load()
    require(meta.equals(reference), "Audit requires the original ordered Phase 4 metadata")
    blocks = _blocks(meta, predictions)
    splits = design(meta)
    _check_legacy(_manifests(meta, splits))
    require(set(history) == {f"{r}_{f}" for r, f, *_ in splits}, "Unexpected or missing histories")
    codes = pd.factorize(meta.group.to_numpy(), sort=False)[0]
    for rep, fold, seed, tr, te, inner in splits:
        obs = blocks[rep].iloc[te]
        require(obs.fold.eq(fold).all() and np.allclose(obs.prevalence, meta.pcr.iloc[tr].mean(),
                rtol=0, atol=1e-12), "Test membership or training prevalence differs")
        jobs = history[f"{rep}_{fold}"]
        require(set(jobs) == set(MODELS), "Missing or additional model histories")
        outer_pair, inner_pairs = _pair(tr, te), [_pair(t, v) for t, v in inner]
        sizes = np.asarray([len(v) for _, v in inner])
        calibration = _calibration(meta, codes, inner, seed)
        held, moments, active = _reference(raw, weights, tr, te)
        n_groups = len(np.unique(codes[tr]))
        for model, run in jobs.items():
            _check_membership(model, run, seed, n_groups, outer_pair, inner_pairs)
            _check_tuning(run, GRIDS[run["family"]], sizes)
            _check_calibration(run, calibration, len(tr))
            _check_features(run, held, moments, active, obs[model].to_numpy())
    return dict(repeats=len(SEEDS), participants=len(meta), groups=meta.group.nunique(),
                outer_folds=len(splits), inner_folds=4*len(splits), calibration_folds=12*len(splits),
                model_histories=len(MODELS)*len(splits), held_out_rows=len(predictions),
                model_probabilities=len(MODELS)*len(predictions),
                ridge_probabilities_reconstructed=len(VARIANTS)*len(predictions))


if __name__ == "__main__":
    from phase4.features import load
    prepare(load()[0])
    print("Verified 20 repeated partitions with 100 outer and 400 inner folds.")
