"""Within-section Wu Visium contrasts with local block sensitivity checks."""
import io
import json
import re
import tarfile

import numpy as np
import pandas as pd

from audit.wu import ADDITIONAL, COORDS, RAW, SHARED, check, join_positions, read_ids


KEY = ["section_id", "spot_barcode"]
SECTIONS = set(SHARED) | ADDITIONAL
META = ["section_id", "overlap_sample_id", "lab_group", "subtype", "treatment_status"]
METRICS = ["nmf_score", "marker_score", "pan_score", "pan_no_lum_score",
           "LRRC15", "FAP", "LRRC15_detected", "FAP_detected", "log_depth"]
GRIDS = {"primary": (8, 0), "shifted": (8, 4), "coarse": (16, 0)}
MIN_BLOCKS = 4
MIN_SPOTS = 3


def original_ids():
    """Independently load the deposited barcode, pathology and coordinate axes."""
    inputs = [
        ("metadata.tar.gz", r"metadata/(\w+)_metadata\.csv", "metadata"),
        ("spatial.tar.gz", r"spatial/(\w+)_spatial/tissue_positions_list\.csv", "positions"),
        ("filtered_count_matrices.tar.gz",
         r"filtered_count_matrices/(\w+)_filtered_count_matrix/barcodes\.tsv\.gz", "barcodes")]
    records = {section: {} for section in SECTIONS}
    for filename, pattern, key in inputs:
        with tarfile.open(RAW / filename, "r|gz") as archive:
            for item in archive:
                match = re.fullmatch(pattern, item.name)
                if not (item.isfile() and match):
                    continue
                section = match.group(1)
                check(section in records and key not in records[section], "Unexpected Wu section file")
                buf = io.BytesIO(archive.extractfile(item).read())
                if key == "metadata":
                    entry = pd.read_csv(buf, index_col=0, keep_default_na=False)
                elif key == "positions":
                    entry = pd.read_csv(buf, index_col=0, header=None, names=COORDS)
                else:
                    entry = read_ids(buf, key)
                records[section][key] = entry
    return records


def check_section(section, frame, raw):
    """Match IDs before comparing every deposited position and label."""
    check(set(raw) == {"metadata", "barcodes", "positions"}, "Missing source file")
    original = join_positions(section, raw["metadata"], raw["positions"])
    original = original.set_index("spot_barcode")
    ordered = frame.sort_values("matrix_column")
    check(frame.section_id.eq(section).all() and frame.spot_barcode.is_unique, "Unexpected section-spot key")
    check(np.array_equal(ordered.matrix_column.to_numpy(), np.arange(1, len(frame) + 1)),
          "Non-contiguous matrix columns")
    check(raw["barcodes"].equals(pd.Index(ordered.spot_barcode)) and set(original.index) == set(raw["barcodes"]),
          "Barcode and matrix axes disagree")
    expected = original.loc[ordered.spot_barcode]
    for col in COORDS[1:] + ["Classification", "subtype", "nCount_RNA", "nFeature_RNA",
                            "pathology_missing", "on_tissue_with_label"]:
        check(np.array_equal(ordered[col].to_numpy(), expected[col].to_numpy()),
              f"Raw Wu mismatch in {section} {col}")
    check(ordered.matrix_counts.eq(ordered.nCount_RNA).all() and
          ordered.matrix_features.eq(ordered.nFeature_RNA).all(), "Raw count audit mismatch")
    check(ordered.depth.gt(0).all() and
          (ordered.depth + ordered.LRRC15_counts + ordered.FAP_counts).eq(ordered.matrix_counts).all(),
          "Library depth inconsistent with reserved counts")
    for marker in ("LRRC15", "FAP"):
        counts = ordered[marker + "_counts"]
        check((counts >= 0).all() and np.array_equal(counts, np.floor(counts)), "Invalid target counts")
        check(np.allclose(ordered[marker], np.log1p(1e4 * counts / ordered.depth), atol=1e-6, rtol=1e-6),
              f"{marker} log normalization mismatch")
    return dict(section_id=section, raw_positions=len(raw["positions"]), matched_filtered=len(frame),
                in_tissue=int(ordered.in_tissue.sum()), off_mask=int(ordered.in_tissue.eq(0).sum()),
                unlabeled_on_mask=int((ordered.in_tissue.eq(1) & ordered.pathology_missing).sum()),
                usable=int(ordered.on_tissue_with_label.sum()), stroma=int(ordered.Classification.eq("Stroma").sum()))


def metadata(sections, samples):
    """Only explicit section-to-case links carry case-level treatment metadata."""
    check(sections.section_id.is_unique and set(sections.section_id) == SECTIONS, "Wu section inventory")
    known = samples[samples.sample_id.isin(SHARED.values())].set_index("sample_id")
    check(known.index.is_unique and set(known.index) == set(SHARED.values()), "Case linkage")
    records = []
    for s in sections.itertuples():
        sample = SHARED.get(s.section_id, "")
        check(sample == s.overlap_sample_id, "Unreviewed sample alias")
        if sample:
            check(known.loc[sample, "spatial_id"] == s.section_id, "Asymmetric section linkage")
        records.append(dict(section_id=s.section_id, overlap_sample_id=sample,
                            subtype=s.spatial_subtype, lab_group="Wu_shared" if sample else "additional_lab",
                            treatment_status=known.loc[sample, "treatment_status"] if sample else "unknown"))
    return pd.DataFrame(records)


def prepare(spots, sections, samples, records):
    check(set(spots.section_id) == SECTIONS and not spots.duplicated(KEY).any(), "Incomplete section keys")
    context = metadata(sections, samples)
    result = spots.merge(context, on=["section_id", "subtype"], validate="many_to_one", how="left")
    check(result.lab_group.notna().all(), "Section subtype conflict")
    coords = pd.DataFrame([check_section(section, frame, records[section])
                           for section, frame in result.groupby("section_id")])
    expected = sections.set_index("section_id")
    observed = coords.set_index("section_id").loc[expected.index]
    check(expected.filtered_spots.eq(observed.matched_filtered).all() and
          expected.on_tissue_with_label.eq(observed.usable).all() and
          expected.stroma_only.eq(observed.stroma).all(), "Section coverage conflict")
    result["log_depth"] = np.log1p(result.depth)
    for marker in ("LRRC15", "FAP"):
        result[marker + "_detected"] = result[marker + "_counts"].gt(0).astype(int)
    check(np.isfinite(result[METRICS].to_numpy(dtype=float)).all(), "Missing or infinite spatial scores")
    result["role"] = np.select(
        [~result.on_tissue_with_label, result.Classification.eq("Stroma"),
         result.Classification.str.startswith("Invasive cancer")],
        ["unlabeled_or_off_mask", "stroma", "invasive"], default="other_label")
    coords = coords.merge(context, on="section_id", validate="one_to_one")
    return result, coords


def grid_blocks(frame, comparison, width, offset):
    """Deltas use matched blocks only. Do not mix distinct pathology labels."""
    check(frame.section_id.nunique() == 1, "Spatial contrast crossed sections")
    mix = frame[frame.Classification.isin(["Stroma", comparison]) & frame.on_tissue_with_label].copy()
    mix["block_row"] = (mix.array_row + offset) // width
    mix["block_col"] = (mix.array_col + 2 * offset) // (2 * width)
    totals = mix.groupby(["Classification", "block_row", "block_col"])[METRICS].mean()
    totals["n"] = mix.groupby(["Classification", "block_row", "block_col"]).size()
    a, b = totals.loc["Stroma"], totals.loc[comparison]
    common = a.index[a.n >= MIN_SPOTS].intersection(b.index[b.n >= MIN_SPOTS])
    differences = a.loc[common, METRICS] - b.loc[common, METRICS]
    differences["stroma_spots"] = a.loc[common, "n"]
    differences["comparison_spots"] = b.loc[common, "n"]
    return differences.reset_index()


def summarize_blocks(values):
    """Sensitivity range across single-block deletions, without treating blocks as iid."""
    values = np.asarray(values, dtype=float)
    result = dict(n_blocks=len(values), estimable=len(values) >= MIN_BLOCKS,
                  positive_blocks=int((values > 0).sum()), local_delta=np.nan,
                  loo_min=np.nan, loo_max=np.nan)
    if result["estimable"]:
        medians = [np.median(np.delete(values, j)) for j in range(len(values))]
        result.update(local_delta=float(np.median(values)), loo_min=float(min(medians)),
                      loo_max=float(max(medians)))
    return result


def analyze_section(frame):
    check(frame[META].drop_duplicates().shape[0] == 1, "Multiple cases in section")
    label = frame.iloc[0][META].to_dict()
    included = frame.loc[frame.on_tissue_with_label]
    sizes = included.Classification.value_counts()
    invasive = sorted([k for k in sizes.index if k.startswith("Invasive cancer")], key=lambda k: (-sizes[k], k))
    check("Stroma" in sizes and invasive, "Missing required tissue classes")
    means = included.groupby("Classification")[METRICS].mean()
    rows, blocks = [], []
    for comparison in invasive:
        region = dict(**label, comparison=comparison, dominant=comparison == invasive[0])
        for grid, (width, offset) in GRIDS.items():
            changes = grid_blocks(included, comparison, width, offset)
            if len(changes):
                blocks.append(changes.assign(**region, grid=grid))
            for metric in METRICS:
                rows.append(dict(**region, grid=grid, metric=metric, stroma_spots=int(sizes["Stroma"]),
                                 comparison_spots=int(sizes[comparison]),
                                 paired_stroma_spots=int(changes.stroma_spots.sum()),
                                 paired_comparison_spots=int(changes.comparison_spots.sum()),
                                 section_delta=means.loc["Stroma", metric] - means.loc[comparison, metric],
                                 **summarize_blocks(changes[metric])))
    return rows, blocks


def summarize(contrasts):
    rows = contrasts.loc[contrasts.dominant & contrasts.grid.eq("primary")]
    summary = {}
    for metric, all_sections in rows.groupby("metric"):
        use = all_sections[all_sections.estimable]
        summary[metric] = dict(estimable=len(use), positive=int(use.local_delta.gt(0).sum()),
                               negative=int(use.local_delta.lt(0).sum()),
                               by_section={row.section_id: (float(row.local_delta) if row.estimable else None)
                                           for row in all_sections.itertuples()})
    return summary


def main():
    from phase3.base import OUT, load
    spots, coords = prepare(load("spots"), load("sections"), load("samples"), original_ids())
    keys = META + ["Classification", "role", "on_tissue_with_label"]
    # Include missing pathology in coverage counts only.
    regions = spots.groupby(keys, dropna=False, observed=True).size().rename("spots").reset_index()
    means = (spots[spots.on_tissue_with_label].groupby(keys, dropna=False, observed=True)[METRICS]
             .mean().reset_index())
    regions = regions.merge(means, on=keys, how="left", validate="one_to_one")
    rows, blocks = [], []
    for _, frame in spots.groupby("section_id"):
        effects, local = analyze_section(frame)
        rows.extend(effects)
        blocks.extend(local)
    contrasts = pd.DataFrame(rows)
    paired = pd.concat(blocks, ignore_index=True)
    check(not contrasts.duplicated(["section_id", "comparison", "grid", "metric"]).any(),
          "Repeated spatial comparison")
    check(not paired.duplicated(["section_id", "comparison", "grid", "block_row", "block_col"]).any(),
          "Repeated spatial block")
    check(regions.spots.sum() == len(spots), "Lost pathology region")
    support = contrasts[contrasts.dominant & contrasts.grid.eq("primary") & contrasts.metric.eq("nmf_score")]
    coverage = support.set_index("section_id").n_blocks.to_dict()
    check(coverage == {"1142243F": 41, "1160920F": 18, "CID4290": 5, "CID4465": 3,
                       "CID44971": 0, "CID4535": 7}, "Spatial support changed from Phase 1")
    result = dict(filtered_spots=len(spots), sections=len(coords), distinct_tumors=len(coords),
                  sections_with_single_cell=int(coords.overlap_sample_id.ne("").sum()),
                  laboratory_groups=coords.lab_group.value_counts().to_dict(),
                  on_tissue_with_pathology=int(coords.usable.sum()), stroma=int(coords.stroma.sum()),
                  invasive=int(spots.role.eq("invasive").sum()), primary_blocks=coverage,
                  primary_comparison=support.set_index("section_id").comparison.to_dict(),
                  summary=summarize(contrasts))
    for name, table in (("spots", spots), ("coordinates", coords), ("regions", regions),
                        ("blocks", paired), ("contrasts", contrasts)):
        table.to_csv(OUT / f"spatial_{name}.tsv", sep="\t", index=False, lineterminator="\n",
                     float_format="%.10g")
    (OUT / "spatial.json").write_text(json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf8")
    print(f"Verified {len(spots)} spots in {len(coords)} Wu sections, "
          f"{int(support.estimable.sum())} estimable main contrasts.")


if __name__ == "__main__":
    main()
