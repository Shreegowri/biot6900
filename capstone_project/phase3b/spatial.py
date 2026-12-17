"""Apply the frozen programs only after direct morphology and QC reconciliation."""
import numpy as np
import pandas as pd
from audit.atlas import require
from phase3.base import compute, panels
from phase3b.crosscheck import references, check_counts
from phase3b.paths import OUT
from phase3b.sources import write
from phase3b.statistics import analyze
from phase3b.wang import EPI

TISSUE = {"Tumor", "Tumor region", "Stroma cell", "Acellular stroma", "Low TIL stroma",
          "High TIL stroma", "Necrosis", "Fat tissue", "Vessels", "Lactiferous duct",
          "in situ", "Lymphoid nodule", "Lymphocyte", "Nerve", "Heterologous elements"}
BACKGROUND = {"Nothing", "Artefacts", "Hole (whitespace)"}


def fractions(hist):
    require(set(hist)==TISSUE | BACKGROUND and hist.columns.is_unique, "Changed histology classes")
    require(np.isfinite(hist.values).all() and hist.ge(0).all().all() and (hist % 1 == 0).all().all(),
            "Invalid pixel counts")
    pixels = hist.sum(axis=1)
    total = hist[sorted(TISSUE)].sum(axis=1)
    require(pixels.gt(0).all(), "No field of view")
    artefact = hist.Artefacts * 100 > pixels
    eligible = ~artefact & total.gt(0)
    stroma = (hist["Stroma cell"] + hist["Acellular stroma"] + hist["Low TIL stroma"] +
              hist["High TIL stroma"]/2)
    tumor = hist.Tumor + hist["Tumor region"]
    return pd.DataFrame({"stromal_fraction":stroma[eligible]/total[eligible],
                         "tumor_fraction":tumor[eligible]/total[eligible]}), {
        "artefact_exclusions":int(artefact.sum()), "no_tissue":int((~artefact & (total == 0)).sum())}


def measure(spot, genes, ref):
    audit = check_counts(spot,ref)
    require(spot.has_annotation.eq(spot.section_id.map(ref.hasAnnot)).all(), "Unexpected annotation")
    hist = spot.filter(regex=r"^hist_").rename(columns=lambda s:s[5:])
    require(hist[~spot.has_annotation].isna().all().all(), "Pixels assigned to unannotated section")
    f, removed = fractions(hist.loc[spot.has_annotation])
    audit.update(removed, annotated=int(spot.has_annotation.sum()), retained=len(f))
    sub = spot.loc[f.index]
    require(sub.sample_id.nunique()==94, "Report entirely excluded specimens")
    w, names = panels()
    target = genes.loc[genes.requested].set_index("symbol")
    require(target.index.is_unique and target.one_to_one.all() and target.hgnc_id.is_unique
            and set(target.index)==set(names + EPI) and target.index.equals(pd.Index(target.reference_symbol))
            and target.loc[names,"n_samples"].eq(94).all(), "Feature mapping changed")
    require(spot[names].notna().all().all(), "Incomplete signature")
    missing = spot[EPI].isna()
    require(missing.any(axis=1).equals(spot.sample_id.eq("76")) and
            missing.columns[missing.any()].tolist()==["KRT14"], "Review control coverage")
    audit["specimens_missing_epithelial_control"] = 1
    scores = compute(sub[names],sub.total,w)
    scores["epithelial_score"] = np.log1p(sub[EPI].mul(10000/scores.depth,axis=0)).mean(
        axis=1, skipna=False)
    for name in ["nmf_score","marker_score"]:
        scaled = 10000/(sub.total-sub.FAP-sub.LRRC15)
        alt = sum(np.log1p(scaled*sub[g])*weight for g,weight in w[name].items())
        np.testing.assert_allclose(scores[name], alt, atol=1e-12, rtol=1e-12)
    return pd.concat([sub[["sample_id","section_id","spot_id"]],f,scores],axis=1), audit


def run():
    refs = references()
    raw = pd.read_csv(OUT/"wang_spots.tsv.gz",sep="\t",dtype={"sample_id":str})
    genes = pd.read_csv(OUT/"wang_genes.tsv",sep="\t",keep_default_na=False)
    data, audit = measure(raw, genes, refs)
    table, stats = analyze(data)
    require(len(table)==94 and table.sample_id.is_unique, "Specimen accounting")
    # Check the principal comparison using a separate aggregation.
    keep = data.stromal_fraction.ge(.5) ^ data.tumor_fraction.ge(.5)
    means = data.loc[keep].groupby(["sample_id",data.stromal_fraction.ge(.5)]).nmf_score.agg(
        ["mean","size"]).unstack()
    valid = means["size"].fillna(0).min(axis=1).ge(10)
    delta = (means["mean"][True]-means["mean"][False])[valid]
    actual = table[table.eligible].set_index("sample_id").delta_nmf_score
    require(set(delta.index)==set(actual.index), "Eligible set mismatch")
    np.testing.assert_allclose(delta.loc[actual.index], actual, atol=1e-12)
    table.to_csv(OUT/"specimens.tsv",sep="\t",index=False,float_format="%.12g")
    write(OUT/"spatial.json",dict(audit=audit,**stats))
    return stats
