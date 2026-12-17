"""Cross-study identifiers and feature availability. No response modeling."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import pandas as pd

from audit.atlas import WU, require

ROOT = Path("data/derived")
OUT = ROOT / "crosswalk"
MARKERS = ("COL11A1", "PI16", "FAP", "LRRC15", "COL1A1", "COL8A2", "PDGFRA", "DPT", "CA12", "LAMP5")


def read(name, **kwargs):
    return pd.read_csv(ROOT / name, sep="\t", dtype=str, keep_default_na=False, **kwargs)


def write(frame, name):
    frame.to_csv(OUT/name, sep="\t", index=False, lineterminator="\n",
                 compression={"method":"gzip","mtime":0} if name.endswith(".gz") else None)


def wu_intersection(atlas, cells):
    a = atlas.loc[atlas.batch == WU].copy()
    require(a.atlas_id.str.startswith("wu_natgen__").all(), "Unexpected Wu cell prefix")
    require(a.donor_id.str.startswith("wu_natgen_").all(), "Unexpected Wu sample prefix")
    a["sample_id"] = a.donor_id.str.removeprefix("wu_natgen_")
    a["cell_id"] = a.atlas_id.str.removeprefix("wu_natgen__")
    require(a.cell_id.str.split("_").str[0].eq(a.sample_id).all(), "Atlas sample prefix disagreement")
    require(cells.cell_id.str.split("_").str[0].eq(cells.sample_id).all(), "Wu sample prefix disagreement")
    require(set(a.sample_id) == set(cells.sample_id), "Different Wu sample sets")
    both = a.merge(cells, on=["sample_id", "cell_id"], how="outer", validate="one_to_one", indicator=True)
    require(not (both._merge == "left_only").any(), "Unresolved atlas cell")
    return both


def overlap():
    atlas = read("atlas/cells.tsv.gz", usecols=["atlas_id","batch","donor_id","is_caf","counts","genes_detected"])
    wu = read("wu/cells.tsv.gz", usecols=["sample_id","cell_id","celltype_major","matrix_counts","matrix_features"])
    cells = wu_intersection(atlas, wu)
    cells["wu_caf"] = cells.celltype_major.eq("CAFs")
    cells["atlas_caf"] = cells.is_caf.eq("True")
    cells["both"] = cells._merge.eq("both")
    cells["both_caf"] = cells.wu_caf & cells.atlas_caf
    cells["total_equal"] = cells.both & cells.counts.eq(cells.matrix_counts)
    cells["features_equal"] = cells.both & cells.genes_detected.eq(cells.matrix_features)
    counts = cells.groupby("sample_id",as_index=False).agg(wu_cells=("cell_id","size"),
        shared_cells=("both","sum"),wu_caf=("wu_caf","sum"), atlas_caf=("atlas_caf","sum"),
        shared_caf_calls=("both_caf","sum"), equal_count_totals=("total_equal","sum"),
        equal_detected_features=("features_equal","sum"))
    counts["wu_only"] = counts.wu_cells-counts.shared_cells
    write(cells,"wu_cell_links.tsv.gz")
    write(counts,"wu_counts.tsv")
    return {c:int(counts[c].sum()) for c in counts if c!="sample_id"}


def identifiers():
    a = read("atlas/specimens.tsv")
    i = read("ispy/patients.tsv")
    h = read("hatzis/patients.tsv")
    require(i.patient_id.is_unique and h.patient_id.is_unique, "Duplicate clinical unit")
    require(not set(i.gsm)&set(h.geo_accession), "Shared clinical accession")
    # Source-local labels can coincide by accident. These are never patient joins.
    entries = {"ispy2": set(i.patient_id),"hatzis":set(h.sample_id)}
    for batch, frame in a.groupby("batch"):
        entries[batch] = set(frame.donor_id)
    rows = [(x,y,len(entries[x]&entries[y])) for x,y in combinations(entries,2)]
    write(pd.DataFrame(rows,columns=["source_a","source_b","shared_literal_labels"]), "label_intersections.tsv")
    return {"clinical_gsm_overlap":0,"patient_label_matches":sum(r[-1] for r in rows),
            "person_overlap_between_independently_pseudonymized_cohorts":"not directly testable"}


def gene_lookup(hgnc):
    """Strict cross-validation of IDs. No alias-only rescue or implicit collapsing."""
    require(hgnc.hgnc_id.is_unique and hgnc.symbol.is_unique and hgnc.status.eq("Approved").all(),
            "HGNC reference key failure")
    lookup = {}
    for key in ("symbol","prev_symbol","entrez_id","ensembl_gene_id"):
        table = defaultdict(set)
        for x, stable in zip(hgnc[key],hgnc.hgnc_id):
            for token in x.split("|"):
                if token:
                    table[token].add(stable)
        lookup[key] = table
    return lookup


def resolve(lookup, symbol, key="", value=""):
    direct = lookup["symbol"].get(symbol,set())
    valid = direct or lookup["prev_symbol"].get(symbol,set())
    if len(valid) > 1:
        return "", "ambiguous_symbol"
    if key:
        ids = lookup[key].get(value,set())
        if len(ids) != 1:
            return "", "unknown_or_nonunique_stable_id"
        if valid and valid != ids:
            return "", "id_symbol_disagreement"
        return next(iter(ids)), "stable_id" if not valid else "concordant"
    if valid:
        return next(iter(valid)), "approved_symbol" if direct else "previous_symbol"
    return "", "unresolved_symbol"


def gene_audit():
    ref = pd.read_table("data/raw/atlas/hgnc_complete_set_2026-12-04.tsv", dtype=str,
                        keep_default_na=False)
    lookup = gene_lookup(ref)
    count_table = ref.set_index("hgnc_id")[["symbol","entrez_id","ensembl_gene_id"]].copy()
    maps = {}
    spatial = read("wu/spatial_genes.tsv.gz")
    require(not spatial.duplicated(["section_id", "symbol"]).any(), "Duplicate symbol in section")
    shared = spatial.groupby("symbol",as_index=False).section_id.nunique()
    sources = {"atlas":(read("atlas/genes.tsv"), "ensembl_id", "ensembl_gene_id"),
               "wu_sc":(read("wu/genes.tsv"), "matrix_row", ""),
               "wu_bulk":(read("wu/bulk_genes.tsv.gz"), "matrix_row",""),
               "wu_spatial":(shared[shared.section_id==spatial.section_id.nunique()], "symbol",""),
               "ispy":(read("ispy/genes.tsv"),"row",""),
               "hatzis":(read("hatzis/genes.tsv"),"probe_id","entrez_id")}
    for dataset, (df, row_key, stable) in sources.items():
        require(df[row_key].is_unique, f"Duplicate source key in {dataset}")
        raw = df[row_key] if stable=="ensembl_gene_id" else (
              df[stable] if stable else [""]*len(df))
        results = [resolve(lookup, sym, stable, val) for sym,val in zip(df.symbol,raw)]
        records = pd.DataFrame(results, columns=["hgnc_id","mapping"])
        records["source_id"] = df[row_key].to_numpy()
        records["source_symbol"] = df.symbol.to_numpy()
        records["reference_symbol"] = records.hgnc_id.map(count_table.symbol)
        records["one_to_one"] = records.hgnc_id.ne("") & ~records.hgnc_id.duplicated(keep=False)
        if dataset=="hatzis":
            records["x_probe"] = df.x_probe.to_numpy()
        count_table[dataset] = records.hgnc_id.value_counts().reindex(count_table.index,fill_value=0)
        maps[dataset] = {"source_rows":len(df),"mapping":records.mapping.value_counts().to_dict(),
                         "one_to_one":int(records.one_to_one.sum())}
        write(records, dataset+"_features.tsv.gz")
    m = list(sources)
    # Membership, not imputation or averaging. A gene with 2 probes remains 2 probes.
    count_table["all_present"] = count_table[m].gt(0).all(axis=1)
    count_table["all_one_to_one"] = count_table[m].eq(1).all(axis=1)
    count_table["development_one_to_one"] = count_table[["atlas","ispy","wu_sc","wu_bulk"]].eq(1).all(axis=1)
    write(count_table.reset_index(), "hgnc_inventory.tsv.gz")
    anchors = count_table.loc[count_table.symbol.isin(MARKERS), ["symbol", *m]].set_index("symbol")
    require(set(anchors.index)==set(MARKERS), "Unresolved sentinel genes")
    write(anchors.reset_index(), "anchors.tsv")
    return {"sources":maps,"genes_present_all":int(count_table.all_present.sum()),
            "one_to_one_all":int(count_table.all_one_to_one.sum()),
            "one_to_one_discovery_bridge_trial":int(count_table.development_one_to_one.sum()),
            "feature_counts_by_symbol":anchors.to_dict(orient="index")}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    out = {"identifier_inventory":identifiers(), "wu_to_atlas":overlap(),
           "feature_availability":gene_audit()}
    Path("reports/crosswalk.json").write_text(json.dumps(out, indent=2,sort_keys=True)+"\n",
                                              encoding="utf8")
    print(json.dumps(out["wu_to_atlas"]))
    print((OUT/"anchors.tsv").read_text())


if __name__ == "__main__":
    main()
