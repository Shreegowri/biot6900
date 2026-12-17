"""Outcome-free feature coverage and within-donor expression specificity checks."""
import csv
import gzip
import json
import h5py
from anndata.io import read_elem
import numpy as np
import pandas as pd

from audit.atlas import require
from audit.fetch import RAW, LOCK, check, manifest
from phase2.input import OUT, table
BASE = OUT
from phase2.qc import PANELS
from phase2.select import iter_csr

MARKERS = ("COL1A1","COL1A2","COL3A1","COL5A1","COL5A2","COL11A1","CTHRC1","POSTN",
           "THBS2","MMP11","COL10A1","INHBA","COMP")
CANDIDATES = {"proliferation": ("MKI67","BIRC5","CCNB1","MYBL2","AURKA"),
              "immune": PANELS["immune"], "general_fibroblast": PANELS["fibroblast"]}
RESERVED = {"FAP","LRRC15"}


def coverage(panels):
    """Only precomputed feature availability and identifiers, never a trial outcome."""
    features = table("crosswalk/ispy_features.tsv.gz")
    genes = table("ispy/genes.tsv")
    joined = features.merge(genes, left_on=["source_id","source_symbol"],
                            right_on=["row","symbol"], how="outer", validate="1:1", indicator=True)
    require(joined._merge.eq("both").all(), "Trial feature axis changed")
    unique = joined[joined.one_to_one.eq("True")].set_index("reference_symbol")
    require(unique.index.is_unique, "Conflicting symbol")
    inventory = table("crosswalk/hgnc_inventory.tsv.gz").set_index("symbol")
    require(inventory.index.is_unique, "Ambiguous HGNC symbol")
    records = []
    for panel, symbols in panels.items():
        require(not set(symbols) & RESERVED and len(symbols)==len(set(symbols)), "Invalid marker list")
        for gene in symbols:
            info = inventory.loc[gene]
            n_missing = int(unique.loc[gene,"n_missing_primary"]) if gene in unique.index else None
            records.append({"panel":panel,"gene":gene, "trial_unique":gene in unique.index,
                            "source_symbol":unique.loc[gene,"source_symbol"] if gene in unique.index else "",
                            "trial_missing":n_missing, "complete": n_missing == 0,
                            **{k:int(info[k]) for k in ["atlas","wu_sc","wu_bulk","wu_spatial","ispy","hatzis"]}})
    return pd.DataFrame(records)


def complete_intersection(availability, observed):
    base = set().union(*(set(availability.loc[availability.panel.eq(p),"source_symbol"])
                         for p in CANDIDATES))
    results = {}
    for label, extra in (("M2_candidates", set()), ("M3_fixed", {"fixed_marker"}),
                         ("M3_nmf", {"nmf_candidate"})):
        genes = base | set(availability.loc[availability.panel.isin(extra),"source_symbol"])
        if "" in genes:
            results[label] = None
            continue
        patterns = np.vstack([observed[g] for g in sorted(genes)])
        results[label] = dict(unique_genes=len(genes), complete_profiles=int(patterns.all(axis=0).sum()),
                              total_profiles=patterns.shape[1])
    return results


def joint_coverage(availability):
    """Count joint nonmissing profiles. Never request the response or demographic columns."""
    profiles = table("ispy/profiles.tsv", ["profile_id","primary","patient_id"])
    chosen = profiles[profiles.primary.eq("True")]
    require(len(chosen)==987 and chosen.patient_id.is_unique and profiles.profile_id.is_unique,
            "Trial selection changed")
    key, = [k for k in manifest(["ispy"]) if "geneLevel" in k]
    check(RAW/key, manifest(["ispy"])[key], json.loads(LOCK.read_text(encoding="utf8"))["files"][key])
    symbols = set(availability.source_symbol)-{""}
    observed = {}
    with gzip.open(RAW/key,"rt",encoding="utf8",newline="") as stream:
        records = csv.reader(stream,delimiter="\t")
        header = pd.Index(next(records))
        require(header.is_unique and set(header)==set(profiles.profile_id),"Invalid trial columns")
        take = header.get_indexer(chosen.profile_id)
        for row in records:
            if row[0] in symbols:
                require(row[0] not in observed and len(row)==len(header)+1,"Duplicate or short row")
                observed[row[0]] = np.array([v!="NA" for v in row[1:]])[take]
    require(set(observed)==symbols,"Missing trial row")
    for r in availability[availability.trial_unique].itertuples():
        require((~observed[r.source_symbol]).sum()==r.trial_missing,"Trial coverage mismatch")
    return complete_intersection(availability,observed)


def summarize_pairs(frame, key, minimum=20):
    """Patient-matched score differences between passing cell compartments."""
    grouped = frame.groupby(["patient_id","annotation"],observed=True)[key].agg(["size","mean"])
    values = grouped.loc[grouped["size"]>=minimum,"mean"].unstack()
    rows = []
    for name in ("Epithelial","Immune","Mural","Endothelial","Myofibroblast"):
        delta = ((values.CAF-values[name]).dropna() if name in values else pd.Series(dtype=float))
        row = {"score":key,"contrast":"CAF vs "+name,"patients":len(delta),
               "caf_higher":int((delta>0).sum())}
        for q in [25,50,75]:
            row[f"p{q}"] = float(delta.quantile(q/100)) if len(delta) else None
        rows.append(row)
    return rows


def scores(weights):
    """Use the same candidate weights, normalization and exclusion list as training."""
    symbols = list(weights.symbol)
    require(len(symbols)==len(set(symbols))==20 and not set(symbols)&RESERVED
            and np.isclose(weights.weight.sum(),1) and weights.weight.gt(0).all(),"Invalid weights")
    gc = pd.read_csv(BASE/"qc.tsv.gz",sep="\t",keep_default_na=False,index_col="atlas_id",
                     usecols=["atlas_id","batch","patient_id","annotation","selected_caf","qc_pass"])
    with h5py.File(BASE/"discovery.h5ad") as f:
        obs = read_elem(f["obs"])
        require(gc.index.is_unique and gc.index.equals(obs.index)
                and np.array_equal(obs.patient_id.to_numpy(),gc.patient_id.to_numpy()),"Displaced QC")
        names = read_elem(f["var"]).index
        ix = names.get_indexer(symbols+list(MARKERS))
        forbidden = names.get_indexer(sorted(RESERVED))
        require(min(ix)>=0 and min(forbidden)>=0, "Missing discovery feature")
        v = np.zeros((len(obs),2))
        for i,j,x in iter_csr(f["X"]):
            denom = x.sum(axis=1,dtype=np.int64).A1-x[:,forbidden].sum(axis=1).A1
            require(denom.min()>0,"Zero library")
            y = np.log1p(x[:,ix].toarray().astype(float)*(1e4/denom[:,None]))
            v[i:j,0] = y[:,:20] @ weights.weight.to_numpy()
            v[i:j,1] = y[:,20:].mean(axis=1)
    gc["nmf_score"],gc["marker_score"] = v.T
    mask = gc.qc_pass & (gc.annotation.ne("CAF") | gc.selected_caf)
    if OUT == BASE/"primary":
        mask &= gc.batch.ne("wang_2024")
    return gc[mask].copy()


def main():
    weights = pd.read_csv(OUT/"nmf_weights.tsv",sep="\t",keep_default_na=False)
    panels = {**CANDIDATES, "fixed_marker":MARKERS,"nmf_candidate":list(weights.symbol)}
    availability = coverage(panels)
    availability.to_csv(OUT/"bridge_features.tsv",sep="\t",index=False)
    report = {"availability":{},"joint_coverage":joint_coverage(availability),
              "m2_lists_overlap_with_nmf":sorted(
        set(weights.symbol) & set().union(*CANDIDATES.values()))}
    for panel,d in availability.groupby("panel"):
        report["availability"][panel] = dict(genes=len(d),trial_complete=int(d.complete.sum()),
            trial_problems=sorted(d.loc[~d.complete,"gene"]),wu_bulk_unique=int(d.wu_bulk.eq(1).sum()),
            hatzis_unique=int(d.hatzis.eq(1).sum()))
    d = scores(weights)
    selected = d[d.selected_caf].copy()
    model = pd.read_csv(OUT/"nmf_cells.tsv.gz",sep="\t",index_col="atlas_id")
    require(model.index.is_unique and set(selected.index)==set(model.index), "Inconsistent CAF rows")
    summary = []
    for key in ["nmf_score","marker_score"]:
        diff = np.abs(model.loc[selected.index,key].to_numpy()-selected[key].to_numpy())
        require(np.isfinite(diff).all() and diff.max()<1e-5, f"Independent calculation failed: {key}")
        summary.extend(summarize_pairs(d,key))
    report["specificity"] = summary
    report["cells_reconciled"] = len(selected)
    pd.DataFrame(summary).to_csv(OUT/"bridge_contrasts.tsv",sep="\t",index=False,float_format="%.9g")
    (OUT/"bridge.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
