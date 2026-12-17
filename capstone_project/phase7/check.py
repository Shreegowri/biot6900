"""Recalculate the Phase 7 results from the metrics for each repeat using plain Python.

Run python -m phase7.check. No raw data, environment packages or file writes.
This verifies aggregate arithmetic and study definitions. Patient-level
identity, leakage checks and refits require the full data workflow.
"""
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev


ROOT = Path(__file__).resolve().parents[1] / "evidence" / "phase7"
DIRECTION = {"brier": -1, "roc_auc": 1, "average_precision": 1, "log_loss": -1}
FIELDS = [*DIRECTION, "mean_prediction", "calibration_slope"]
PANELS = ("id_b", "id_caf", "id_endo", "id_mural", "id_myeloid", "id_tnk")
DROPS = (*PANELS, "immune", "stroma")
HEAD = ("M1", "M2", "M3", "B")
SHOW = ["M0", *("ridge_"+k for k in HEAD), "ridge_P_control", "ridge_status",
        *("nn_"+k for k in HEAD)]
MODELS = [*SHOW, *("ridge_drop_"+k for k in DROPS)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def compare(actual, expected, label):
    require(isclose(float(actual), expected, abs_tol=1e-12, rel_tol=0), f"Mismatch in {label}")


def registry(root):
    audit = json.loads((root/"clinical/audit.json").read_text(encoding="utf8"))
    lock = json.loads((root/"lock.json").read_text(encoding="utf8"))
    require(lock == audit["lock"] and {"registry", "selected", "transfer", "wu"} <= set(lock),
            "Clinical reference to frozen biological screen changed")
    for table, digest in lock.items():
        source = (root/(table+".tsv")).read_text(encoding="utf8")
        require(sha256(source.encode()).hexdigest() == digest, "Unexpected source for "+table)
    rows = read(root/"registry.tsv")
    require(len(rows) == 28 and {r["panel"] for r in rows if r["included"] == "True"} == set(PANELS),
            "Changed eligibility screen")
    selected = read(root/"selected.tsv")
    require(len({r["gene"] for r in selected}) == len(selected)
            and {r["panel"] for r in selected} == set(PANELS), "Changed panel membership")
    for label in PANELS:
        genes = [r["gene"] for r in selected if r["panel"] == label]
        require(genes == audit["panels"][label], "Changed genes in "+label)
    sizes = {k: audit[k] for k in ("patients", "events", "groups", "folds", "repeats")}
    require(sizes == dict(patients=955, events=307, groups=953, folds=100, repeats=20),
            "Unexpected cohort size or validation structure")
    design = audit["models"]
    require(set(design) == set(MODELS)-{"M0"}, "Incorrect study arms")
    for family in ("ridge_", "nn_"):
        for key, spec in [("M1", "C"), ("M2", "A Q"), ("M3", "A Q "+" ".join(PANELS)), ("B", "A Q P I")]:
            require(design[family+key] == spec, "Changed specification for "+family+key)
    require(design["ridge_P_control"] == "A Q P "+" ".join(PANELS)
            and design["ridge_status"] == "C Q "+" ".join(PANELS), "Changed sensitivity controls")
    immune = {"id_b", "id_myeloid", "id_tnk"}
    blocks = {"immune": immune, "stroma": set(PANELS)-immune}
    for name in DROPS:
        kept = [k for k in PANELS if k not in blocks.get(name, {name})]
        require(design["ridge_drop_"+name].split() == ["A", "Q", *kept], "Invalid omission "+name)
    return len(selected)


def summarize(metrics):
    """Compile every model and repeat by key. Reject duplicate or incomplete partitions."""
    grouped = {k: {} for k in MODELS}
    for row in metrics:
        key, repeat = row["model"], int(row["repeat"])
        require(key in grouped and 0 <= repeat < 20 and repeat not in grouped[key],
                "Unexpected model or duplicate partition")
        require((row["n"], row["events"]) == ("955", "307"), "Mismatched patient count")
        if key == "M0":
            require(row["calibration_slope"] == "", "Prevalence slope must be omitted")
        fields = FIELDS[:-1] if key == "M0" else FIELDS
        values = {k: float(row[k]) for k in fields}
        require(all(isfinite(x) for x in values.values()), "Non-finite metric")
        grouped[key][repeat] = values
    require(all(len(items) == 20 for items in grouped.values()), "Incomplete repeat set")
    return {k: {field: [partitions[r][field] for r in range(20)]
                for field in partitions[0]} for k, partitions in grouped.items()}


def replay(root=ROOT):
    n_genes = registry(root)
    folder = root/"clinical"
    series = summarize(read(folder/"metrics.tsv"))
    published = read(folder/"summary.tsv")
    require(len(published) == len(series) and {r["model"] for r in published} == set(series),
            "Missing or duplicate summary")
    means = {}
    for row in published:
        k = row["model"]
        means[k] = {}
        for field, values in series[k].items():
            means[k][field] = fmean(values)
            compare(row[field], means[k][field], f"{k} {field}")
            compare(row[field+"_sd"], stdev(values), f"{k} {field} split SD")

    # The orientation is always positive when the second configuration improves.
    gains = {}
    for row in read(folder/"paired.tsv"):
        a, b = row["reference"], row["comparison"]
        require((a, b) not in gains and a != b and {a, b} <= series.keys(), "Invalid comparison")
        gains[a, b] = {}
        for field, sign in DIRECTION.items():
            d = [sign*(y-x) for x, y in zip(series[a][field], series[b][field], strict=True)]
            count = sum(z > 0 for z in d)
            gains[a, b][field] = (fmean(d), count)
            for suffix, value in [("_gain", fmean(d)), ("_split_sd", stdev(d)), ("_improved", count)]:
                compare(row[field+suffix], value, f"{a} vs {b} {field}{suffix}")
    expected = {("ridge_drop_"+k, "ridge_M3") for k in DROPS}
    expected.update(("ridge_"+k, "nn_"+k) for k in HEAD)
    for f in ("ridge_", "nn_"):
        expected.add(("M0", f+"M1"))
        expected.update((f+a, f+b) for a, b in (("M1", "M2"), ("M2", "B"), ("M2", "M3"), ("B", "M3")))
    expected.update([("ridge_M3", "ridge_P_control"), ("ridge_B", "ridge_P_control"),
                     ("ridge_M3", "ridge_status")])
    require(set(gains) == expected, "Wrong paired contrasts")
    return n_genes, means, gains


def main():
    n_genes, means, gains = replay()
    print("Phase 7  |  955 participants, 307 pCR events, 953 resampling groups, 20 repeats")
    print(f"Six identity panels ({n_genes} genes) passed. No local NMF panel passed.")
    print("M0 predicts each fold's training response rate. M1 uses receptor status, risk group and arm.")
    print("M2 substitutes continuous receptor RNA for categorical receptor status.")
    print("M3 adds six identity scores to M2. B adds proliferation and broad immune scores to M2.")
    print("P_control adds proliferation to M3. Status restores clinical receptor status to M3.")
    print("\nMean held-out performance")
    print("Model               Brier   AUROC      AP   Log loss    Slope  Mean risk")
    for model in SHOW:
        a = means[model]
        slope = format(a["calibration_slope"], ".3f") if model != "M0" else "--"
        print(f"{model:<17} {a['brier']:.5f}  {a['roc_auc']:.4f}  {a['average_precision']:.4f}"
              f"     {a['log_loss']:.4f}  {slope:>7}     {a['mean_prediction']:.2%}")
    print("\nPaired differences. Positive values favor the second model.")
    print("Omission rows compare the reduced model with all six panels.")
    print("Reference              Comparison         Brier gain   AUROC gain   Lower Brier")
    for (left, right), row in gains.items():
        gain, wins = row["brier"]
        print(f"{left:<22} {right:<17} {gain:+.6f}    {row['roc_auc'][0]:+.6f}        {wins:2}/20")
    print(f"\nVerified {len(means)*20} model-repeat rows, {len(means)} summaries and {len(gains)} contrasts.")
    print("Repeated splits reuse participants. This check uses aggregates and does not refit models.")


if __name__ == "__main__":
    main()
