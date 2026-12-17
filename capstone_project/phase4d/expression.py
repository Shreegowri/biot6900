"""Read additional I-SPY2 genes without changing the locked 955-person population."""
import csv
import gzip
import json
import logging

import numpy as np
import pandas as pd

from audit.atlas import require
from audit.fetch import RAW, LOCK, check, manifest
from phase2.input import table
from phase3.base import frozen_file
from phase3.trial import cohort
from phase5.assay import PLATFORMS, _series_key, _trial_profiles

LOG = logging.getLogger(__name__)


def expression(symbols: list[str], raw: pd.DataFrame, *, keep_incomplete=False) -> pd.DataFrame:
    """Return approved genes in request order, with no imputation or scaling.

    Duplicate requests collapse in first-occurrence order. Unavailable covers
    unmatched or ambiguous symbols. Incomplete gives missing counts among the
    locked participants. Both diagnostics are logged and attached to the result.
    By default only complete genes are returned. The optional incomplete mode
    retains measured missing values as NaN, never unmapped or ambiguous genes.
    """
    require(all(isinstance(s, str) and s and s.strip() == s for s in symbols),
            "Expected unpadded HGNC symbols")
    wanted = list(dict.fromkeys(symbols))
    rows, prior = cohort()
    nmf = frozen_file("nmf_weights.tsv").symbol
    require(len(nmf) == 20 and nmf.is_unique and set(nmf) <= set(prior.columns)
            and raw.index.is_unique and raw.columns.is_unique and set(raw.index) == set(rows.index)
            and set(prior.columns) <= set(raw.columns), "Changed patient or original gene axis")
    rows, prior = rows.loc[raw.index], prior.loc[raw.index]
    require(np.array_equal(prior.to_numpy(), raw.loc[:, prior.columns].to_numpy()),
            "Original expression differs from frozen trial release")

    sources = manifest(["ispy"])
    locked = json.loads(LOCK.read_text(encoding="utf8"))["files"]
    matrix, = [k for k in sources if "geneLevel" in k]
    for k in [matrix, *(_series_key(p) for p in PLATFORMS)]:
        check(RAW / k, sources[k], locked[k])
    profiles = _trial_profiles(rows)
    require(rows.platform.value_counts().to_dict() == {"GPL20078": 638, "GPL30493": 317},
            "Locked platform counts changed")
    cross = table("crosswalk/ispy_features.tsv.gz").set_index("source_id", verify_integrity=True)
    genes = table("ispy/genes.tsv").set_index("row", verify_integrity=True)
    require(len(genes) == 19134 and set(cross.index) == set(genes.index)
            and cross.source_symbol.equals(genes.symbol.reindex(cross.index)), "Crosswalk axis mismatch")
    selected = cross.loc[cross.one_to_one.eq("True")
                         & cross.mapping.isin(["approved_symbol", "previous_symbol"])
                         & cross.reference_symbol.isin(set(wanted) | set(prior.columns))]
    require(selected.reference_symbol.is_unique and selected.hgnc_id.is_unique
            and selected.hgnc_id.ne("").all() and set(prior.columns) <= set(selected.reference_symbol),
            "Ambiguous HGNC mapping or original trial gene absent")
    by_row = selected.reference_symbol.to_dict()
    found = set(by_row.values())
    unavailable = [s for s in wanted if s not in found]
    incomplete, values = {}, {}
    with gzip.open(RAW / matrix, "rt", encoding="utf8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = pd.Index(next(reader))
        require(header.is_unique and len(header) == 988 and set(header) == set(profiles),
                "Wrong original profile axis")
        positions = header.get_indexer(rows.profile_id)
        require((positions >= 0).all() and np.array_equal(positions + 1, rows.column.astype(int)),
                "Locked profile positions differ")
        original = table("ispy/profiles.tsv", ["profile_id", "gsm", "platform", "primary"])
        original = original.set_index("gsm", verify_integrity=True).loc[profiles.index]
        platform = original.platform
        require(np.array_equal(profiles, original.profile_id)
                and platform.value_counts().to_dict() == PLATFORMS,
                "Audit and GEO platform roster disagree")
        # The released per-platform audit counts include all 987 primary profiles.
        primary = original.primary.eq("True")
        require(primary.sum() == 987 and primary.loc[rows.gsm].all(), "Primary roster changed")
        masks = {p: header.isin(profiles[platform.eq(p) & primary]) for p in PLATFORMS}
        for i, record in enumerate(reader, start=1):
            key = str(i)
            if key not in by_row:
                continue
            source = genes.loc[key]
            symbol = by_row[key]
            require(len(record) == len(header) + 1 and record[0] == source.symbol,
                    "Original gene row mismatch")
            full = np.array([np.nan if s == "NA" else float(s) for s in record[1:]])
            require(not np.isinf(full).any() and np.isnan(full).sum() == int(source.n_missing_all),
                    "Unexpected source assay missingness")
            for p, mask in masks.items():
                require(np.isfinite(full[mask]).sum() == int(source["n_observed_" + p]),
                        "Platform-specific coverage changed")
            locked_values = full[positions]
            if symbol in prior:
                require(np.array_equal(locked_values, prior[symbol].to_numpy()),
                        "Original gene values changed: " + symbol)
            if np.isnan(locked_values).any():
                incomplete[symbol] = int(np.isnan(locked_values).sum())
            if keep_incomplete or symbol not in incomplete:
                values[symbol] = locked_values
    require(i == len(genes) and set(values) | set(incomplete) == set(by_row.values())
            and set(nmf) <= set(values), "Incomplete original trial expression")
    result = pd.DataFrame({s: values[s] for s in wanted if s in values}, index=raw.index)
    result.attrs.update(unavailable=unavailable, incomplete=incomplete)
    if unavailable:
        LOG.warning("Unavailable or ambiguous I-SPY2 genes: %s", unavailable)
    if incomplete:
        LOG.warning("Incomplete I-SPY2 genes and missing counts in the 955: %s", incomplete)
    return result
