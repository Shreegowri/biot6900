"""Outcome-blind verification of trial assays and frozen probe aggregation."""
import csv
import gzip
import json

import numpy as np
import pandas as pd

from audit.atlas import require
from audit.fetch import LOCK, RAW, check, manifest
from audit.hatzis import read_annotation
from phase2.input import table
from phase3.base import frozen_file
from phase3.trial import cohort
from phase4.features import definitions
from phase5.config import MISSING, OUT, X_ONLY

HGNC = "atlas/hgnc_complete_set_2026-12-04.tsv"
GPL = "hatzis/GPL96.annot.gz"
GSE = "hatzis/GSE25066_series_matrix.txt.gz"
PLATFORMS = {"GPL20078": 654, "GPL30493": 334}


def _check_inputs():
    sources = manifest(["atlas", "ispy", "hatzis"])
    locked = json.loads(LOCK.read_text(encoding="utf8"))["files"]
    gene_level, = [k for k in sources if k.startswith("ispy/") and "geneLevel" in k]
    for key in [HGNC, GPL, GSE, gene_level, *(_series_key(p) for p in PLATFORMS)]:
        check(RAW / key, sources[key], locked[key])
    return gene_level


def _series_key(platform):
    return f"ispy/GSE194040-{platform}_series_matrix.txt.gz"


def _metadata(stream, accession, platform, n, terms):
    """Read only assay identity and processing fields. Ignore clinical characteristics."""
    fields = {"!Sample_title", "!Sample_geo_accession", "!Sample_platform_id"}
    if platform == "GPL96":
        fields.update(["!Sample_source_name_ch1", "!Sample_data_row_count"])
    data = {}
    processing = []
    series = []
    for line in stream:
        if line.strip() == "!series_matrix_table_begin":
            break
        key = line.partition("\t")[0]
        if key not in fields | {"!Series_geo_accession", "!Sample_data_processing"}:
            continue
        values = next(csv.reader([line], delimiter="\t"))[1:]
        if key == "!Series_geo_accession":
            series.extend(values)
        elif key == "!Sample_data_processing":
            require(len(values) == n, "Wrong processing field width")
            processing.append(values)
        else:
            require(key not in data and len(values) == n, "Unexpected GEO field")
            data[key] = values
    else:
        raise ValueError("No series matrix")
    require(series == [accession] and set(data) == fields and
            set(data["!Sample_platform_id"]) == {platform}, "Unexpected GEO metadata")
    for sample_text in set(zip(*processing)):
        joined = " ".join(sample_text).lower()
        require(all(term.lower() in joined for term in terms), "Processing description changed")
    require(processing and len(set(data["!Sample_geo_accession"])) == n,
            "Missing processing or repeated GSMs")
    return data


def _trial_profiles(rows):
    profiles = []
    for platform, size in PLATFORMS.items():
        with gzip.open(RAW / _series_key(platform), "rt", encoding="utf8", newline="") as handle:
            data = _metadata(handle, "GSE194040", platform, size,
                             ["log2", "75th", "9.5", "mean-collapsed", "ComBat", "linear adjustment"])
        profiles.append(pd.DataFrame(dict(gsm=data["!Sample_geo_accession"],
                                          title=data["!Sample_title"], platform=platform)))
    all_rows = pd.concat(profiles, ignore_index=True).set_index("gsm", verify_integrity=True)
    locked = all_rows.loc[rows.gsm]
    require(all_rows.title.is_unique and
            np.array_equal(locked.title, "ISPY2_" + rows.profile_id) and
            np.array_equal(locked.platform, rows.platform), "Trial platform or identity mismatch")
    return all_rows.title.str.removeprefix("ISPY2_")


def _reference(weights):
    cols = ["symbol", "hgnc_id", "entrez_id", "ensembl_gene_id", "status"]
    hgnc = pd.read_table(RAW / HGNC, dtype=str, keep_default_na=False, usecols=cols)
    ref = hgnc.loc[hgnc.symbol.isin(weights.index), cols].copy()
    require(len(ref) == len(weights) and ref.status.eq("Approved").all(),
            "Missing or unapproved HGNC assignment")
    for col in cols[:-1]:
        require(ref[col].ne("").all() and hgnc[col].isin(ref[col]).sum() == len(ref)
                and ref[col].is_unique, "Ambiguous HGNC field " + col)
    ref = ref.drop(columns="status").set_index("symbol").loc[weights.index]
    trial = table("crosswalk/ispy_features.tsv.gz")
    trial = trial.loc[trial.hgnc_id.isin(ref.hgnc_id)].set_index("reference_symbol")
    require(trial.index.is_unique and set(trial.index) == set(ref.index),
            "I-SPY2 gene assignment mismatch")
    trial = trial.loc[ref.index]
    require(trial.one_to_one.eq("True").all() and trial.mapping.eq("approved_symbol").all()
            and trial.hgnc_id.eq(ref.hgnc_id).all() and trial.source_symbol.eq(ref.index).all()
            and trial.source_id.is_unique, "I-SPY2 mapping not exact")
    ref["ispy_row"] = trial.source_id.astype(int)
    ref["ispy_symbol"] = trial.source_symbol
    ref["panels"] = ["|".join(weights.columns[r > 0]) for r in weights.to_numpy()]
    return ref


def _trial_matrix(key, profiles, rows, x, ref):
    """Check the original expression rows and selected 1-based column positions independently."""
    seen = set()
    with gzip.open(RAW / key, "rt", encoding="utf8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = pd.Index(next(reader))
        pos = rows.column.astype(int).to_numpy()
        require(header.is_unique and len(header) == 988 and set(header) == set(profiles)
                and (pos > 0).all() and np.array_equal(header[pos-1], rows.profile_id),
                "I-SPY2 column mismatch")
        for i, line in enumerate(reader, start=1):
            require(len(line) == len(header) + 1, "Malformed trial row")
            symbol = line[0]
            if symbol in ref.index:
                require(symbol not in seen and i == ref.at[symbol, "ispy_row"] and
                        np.array_equal(np.array([float(line[j]) for j in pos]), x[symbol]),
                        "I-SPY2 feature row or value mismatch")
                seen.add(symbol)
    require(seen == set(x.columns) and i == 19134, "Trial matrix dimensions changed")
    return dict(released_profiles=len(header), released_rows=i, locked_profiles=len(rows),
                platforms=rows.platform.value_counts().to_dict(), genes=len(seen),
                values_matched=int(x.size), selected_range=_range(x),
                scale="Agilent log2, 75th percentile, +9.5, gene means, ComBat/linear adjustments")


def _range(x):
    a = x.to_numpy()
    require(np.isfinite(a).all(), "Nonfinite expression")
    return [float(a.min()), float(a.max())]


def _check_ids(data, ids, columns):
    require(ids.geo_accession.is_unique and ids.patient_id.is_unique and columns.is_unique
            and columns.str.fullmatch(r"GSM\d+").all() and set(columns) == set(ids.geo_accession)
            and list(columns) == data["!Sample_geo_accession"], "GSE25066 accession mismatch")
    reference = ids.set_index("geo_accession").loc[columns]
    require(reference.patient_id.eq(reference.source + ":" + reference.sample_id).all()
            and reference.sample_id.tolist() == data["!Sample_title"]
            and ("breast cancer, sample " + reference.source + "-" + reference.sample_id).tolist()
            == data["!Sample_source_name_ch1"], "GSE25066 specimen mismatch")


def _hatzis_matrix():
    ids = table("hatzis/patients.tsv", ["geo_accession", "patient_id", "source", "sample_id"])
    with gzip.open(RAW / GSE, "rt", encoding="utf8", newline="") as handle:
        data = _metadata(handle, "GSE25066", "GPL96", 508, ["MAS 5.0", "trimmed mean", "600"])
        require(set(data["!Sample_data_row_count"]) == {"22283"}, "Unexpected series size")
        header = next(csv.reader([next(handle)], delimiter="\t"))
        require(header[0] == "ID_REF", "Expected Affymetrix probe IDs")
        columns = pd.Index(header[1:], name="geo_accession")
        _check_ids(data, ids, columns)
        # Numpy reads the numeric part directly into a float64 row. No outcome fields parsed.
        probe_ids = []
        values = np.empty((22283, len(columns)), dtype=np.float64)
        for line in handle:
            if line.strip() == "!series_matrix_table_end":
                break
            probe, sep, numbers = line.partition("\t")
            require(sep and len(probe_ids) < len(values), "Malformed GPL96 row")
            row = np.fromstring(numbers.strip(), sep="\t", dtype=np.float64)
            require(len(row) == len(columns), "Wrong number of GSE25066 values")
            values[len(probe_ids)] = row
            probe_ids.append(probe.strip('"'))
        else:
            raise ValueError("Truncated GSE25066 matrix")
    require(len(probe_ids) == len(values) == len(set(probe_ids)) and np.isfinite(values).all(),
            "Duplicate, incomplete or nonfinite GSE25066 matrix")
    return pd.DataFrame(values, index=pd.Index(probe_ids, name="probe_id"), columns=columns)


def _token_hit(tokens, available):
    pieces = tokens.str.split("///", regex=False).explode().str.strip()
    return tokens.index.isin(pieces.index[pieces.isin(available)])


def _probe_candidates(ref, probes, cross):
    """Require exact primary source identity and independently checked HGNC agreement."""
    candidate = probes.loc[_token_hit(probes.source_symbol, ref.index)
                           | _token_hit(probes.source_entrez, ref.entrez_id)].copy()
    require(candidate.probe_id.is_unique and candidate.status.eq("direct").all()
            and candidate.source_symbol.isin(ref.index).all() and
            candidate.source_symbol.map(ref.entrez_id).eq(candidate.source_entrez).all(),
            "Ambiguous or discordant GPL96 panel probe")
    audited = cross.loc[cross.hgnc_id.isin(ref.hgnc_id)]
    require(audited.source_id.is_unique and set(candidate.probe_id) == set(audited.source_id)
            and audited.mapping.eq("concordant").all(), "GPL96 coverage changed")
    a = audited.set_index("source_id").loc[candidate.probe_id]
    require(np.array_equal(a.source_symbol, candidate.source_symbol)
            and np.array_equal(a.reference_symbol, candidate.source_symbol)
            and np.array_equal(a.hgnc_id, candidate.source_symbol.map(ref.hgnc_id))
            and np.array_equal(a.x_probe, candidate.x_probe.astype(str)),
            "GPL96 gene or specificity mismatch")
    return candidate[["probe_id", "source_symbol", "source_entrez"]]


def _choose(ref, candidates):
    """Keep documented single-gene sets. Prefer non-x probes independently per gene."""
    require(ref.index.is_unique and candidates.probe_id.is_unique and candidates.probe_id.ne("").all()
            and candidates.source_symbol.isin(ref.index).all(), "Ambiguous candidates")
    genes = ref.reset_index().merge(candidates, left_on="symbol", right_on="source_symbol",
                                    how="left", validate="1:m").fillna("")
    present = genes.probe_id.ne("")
    genes["x_probe"] = genes.probe_id.str.endswith("_x_at")
    non_x = present & ~genes.x_probe
    alternative = non_x.groupby(genes.symbol).transform("any")
    genes["selected"] = present & (non_x | ~alternative)
    genes["reason"] = np.select(
        [~present, non_x, genes.selected],
        ["absent_GPL96", "retained_non_x", "fallback_x_only"],
        default="excluded_x_when_non_x_exists")
    return genes.sort_values(["symbol", "probe_id"], ignore_index=True)


def _collapse(matrix, genes):
    selected = genes.loc[genes.selected]
    require(matrix.index.is_unique and matrix.columns.is_unique and selected.probe_id.is_unique
            and selected.probe_id.ne("").all() and selected.probe_id.isin(matrix.index).all()
            and len(selected) > 0, "Inconsistent probe assignments")
    out = {}
    for symbol, group in selected.groupby("symbol", sort=True):
        out[symbol] = np.median(matrix.loc[group.probe_id].to_numpy(), axis=0)
    result = pd.DataFrame(out, index=matrix.columns)
    require(np.isfinite(result.to_numpy()).all(), "Incomplete aggregated data")
    return result


def _coverage(weights, observed):
    panels = {}
    for panel in weights:
        w = weights.loc[weights[panel].gt(0), panel]
        covered = w.index.intersection(observed)
        panels[panel] = dict(original=len(w), measured=len(covered),
                             missing=sorted(set(w.index) - set(observed)),
                             retained_weight=float(w.loc[covered].sum()))
    base = ["proliferation", "immune", "fibroblast"]
    for name, fields in (("M2", base), ("M3", base + ["nmf"]), ("M2_fixed", base + ["fixed"])):
        genes = set(weights.index[weights[fields].gt(0).any(axis=1)])
        panels[name] = dict(original=len(genes), measured=len(genes.intersection(observed)),
                            missing=sorted(genes - set(observed)))
    return panels


def _extract():
    gene_level = _check_inputs()
    rows, x = cohort()
    weights = definitions(x.columns)
    ref = _reference(weights)
    trial = _trial_matrix(gene_level, _trial_profiles(rows), rows, x, ref)
    matrix = _hatzis_matrix()
    probes, _, date = read_annotation(RAW / GPL, matrix.index)
    cross = table("crosswalk/hatzis_features.tsv.gz")
    candidates = _probe_candidates(ref, probes, cross)
    genes = _choose(ref, candidates)
    bridge = frozen_file("bridge_features.tsv")
    counts = candidates.groupby("source_symbol").size()
    require(bridge.gene.eq(bridge.source_symbol).all() and
            bridge.gene.map(counts).fillna(0).eq(bridge.hatzis).all(),
            "Mismatch with original Phase 2 panel coverage")
    measured = _collapse(matrix, genes)
    absent = sorted(set(ref.index) - set(measured.columns))
    x_only = sorted(set(genes.loc[genes.reason == "fallback_x_only", "symbol"]))
    require(measured.shape == (508, 35) and absent == sorted(MISSING)
            and x_only == sorted(X_ONLY), "Unexpected common assay")
    selected = genes.loc[genes.selected]
    stats = dict(
        accession="GSE25066", platform="GPL96", annotation_date=date,
        profiles=len(measured), probes=len(matrix), raw_range=_range(matrix),
        selected_gene_range=_range(measured), probe_status=probes.status.value_counts().to_dict(),
        direct_crosswalk=cross.mapping.value_counts().to_dict(),
        scale="MAS5 global target 600, deposited log2, scaled to 1322 reference genes",
        aggregation="within-sample median on deposited scale, prefer non-_x_at per gene",
        panel_candidates=len(candidates), selected_probes=len(selected),
        selection=genes.reason.value_counts().to_dict(),
        selected_probes_per_gene={str(k): int(v) for k, v in
                                  selected.groupby("symbol").size().value_counts().items()},
        measured_genes=len(measured.columns), missing=absent, x_only=x_only)
    return measured, genes, dict(ispy=trial, hatzis=stats, panels=_coverage(weights, measured.columns))


def expression():
    """Return all GSE25066 rows in released GSM order, with available approved symbols only."""
    return _extract()[0]


def main():
    _, genes, summary = _extract()
    OUT.mkdir(parents=True, exist_ok=True)
    genes.to_csv(OUT / "genes.tsv", sep="\t", index=False, lineterminator="\n")
    (OUT / "assay.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
                                    + "\n", encoding="utf8")
    print("Assay check complete. GSE25066 has 35 of 38 genes. No outcomes used.")


if __name__ == "__main__":
    main()
