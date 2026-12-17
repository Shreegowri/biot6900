"""Fit the response models using the panels selected before looking at pCR.

I kept the same 955 people and the same splits for all comparisons. M2
replaces HR and HER2 status with three RNA measurements. M3 adds the
six eligible cell-type scores. The remaining fits help separate the
contributions of immune expression, proliferation and each cell type."""
import argparse
from hashlib import sha256
import json

from phase4e import clinical as engine
import numpy as np
from phase4.features import load as trial
from phase4d.expression import expression
from phase7.common import OUT, PUBLIC, RESERVED, check, load, require
from phase7.registry import review

DEST = OUT/"clinical"


def locked():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf8"))
    if (PUBLIC/"lock.json").is_file():
        require(lock == json.loads((PUBLIC/"lock.json").read_text(encoding="utf8")), "Registry drift")
    for s, digest in lock.items():
        require(sha256((OUT/(s+".tsv")).read_text(encoding="utf8").encode()).hexdigest()==digest,
                "Changed biological screen "+s)
    registry, frame = review()
    selected = check(load("selected"))
    require(frame.reset_index(drop=True).iloc[:,:3].equals(selected.iloc[:,:3]) and
            np.allclose(frame.weight, selected.weight) and not set(selected.gene)&RESERVED,
            "Invalid clinical membership")
    return {k:v.gene.tolist() for k,v in selected.groupby("panel")}, lock


def design(panels):
    ids = sorted(k for k in panels if k.startswith("id_"))
    act = sorted(k for k in panels if k.startswith("nmf_"))
    require(ids and "id_epithelial" not in ids and len(ids)+len(act)==len(panels),
            "Invalid identity or panel set")
    # C keeps the trial's HR and HER2 calls. A keeps only MammaPrint and arm.
    # Q is ESR1, PGR and ERBB2 RNA. P and I are the proliferation and immune
    # averages I used for the simpler benchmark.
    main = dict(M1="C", M2="A Q", B="A Q P I", M3=" ".join(["A Q", *ids]))
    if act:
        main["M4"] = " ".join(["A Q", *act])
        main["M5"] = " ".join(["A Q", *ids, *act])
    # Keep proliferation on both sides when comparing B with P_control.
    all_terms = ids + act
    variants = dict(main, status=" ".join(["C Q",*all_terms]), P_control=" ".join(["A Q P",*ids]))
    immune = {"id_b","id_myeloid","id_tnk"}
    drop = {t:{t} for t in all_terms}
    drop.update(immune=immune, stroma=set(ids)-immune)
    for key, exclude in drop.items():
        new = " ".join(["A Q",*(t for t in all_terms if t not in exclude)])
        if new not in variants.values():
            variants["drop_"+key] = new
    require(len(set(variants.values()))==len(variants), "Duplicate feature combinations")
    return variants, main


def main(jobs):
    panels, lock = locked()
    variants, both = design(panels)
    DEST.mkdir(parents=True,exist_ok=True)
    meta, raw, w = trial()
    panels.update(P=w.index[w.proliferation.gt(0)].tolist(), I=w.index[w.immune.gt(0)].tolist())
    q = list(engine.RECEPTORS)
    names = list(dict.fromkeys([*q, *(g for p in panels.values() for g in p)]))
    x = expression(names, raw, keep_incomplete=True)
    require(list(x)==names and x.index.equals(meta.index) and len(x)==955 and
            x.count().ge(.95*len(x)).all() and not {"FAP","LRRC15"}&set(names),
            "Missing, reordered or forbidden genes")
    blocks = dict(C=raw.columns[:13].tolist(), A=raw.columns[2:13].tolist(), Q=q)
    require(blocks["C"][:3]==["hr","her2","mp"] and meta.index.equals(raw.index), "Clinical axes")
    blocks.update({k:[k] for k in panels})
    labels = {k:[g for t in spec.split() for g in blocks[t]] for k,spec in variants.items()}
    require(all(len(a)==len(set(a)) for a in labels.values()), "Duplicate covariates")
    idx = {k:[names.index(g) for g in p] for k,p in dict(panels,Q=q).items()}
    data = (raw.iloc[:,:13].to_numpy(float), x.to_numpy(float), idx, names)
    missing = x.isna().sum()
    audit = dict(panels=panels,predictors=labels,lock=lock,receptor_genes=q,
                 missing=missing[missing.gt(0)].to_dict(), rows_with_gaps=int(x.isna().any(axis=1).sum()))
    engine.evaluate(meta,data,audit,jobs,DEST,variants,both,prevalence=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1,17))
    main(parser.parse_args().jobs)
