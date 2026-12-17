"""Compare models on matching splits. Each repeat reuses the same patients."""
from phase4e import clinical as engine
from phase7.common import require
from phase7.clinical import DEST
from phase4.features import load
from phase4e.verify import read
import numpy as np
import pandas as pd


def effects(m):
    m = m.set_index(["model","repeat"],verify_integrity=True).sort_index()
    names = set(m.index.get_level_values("model"))
    main = "M5" if "ridge_M5" in names else "M3"
    pairs = []
    for f in ["ridge_","nn_"]:
        pairs.append(("M0", f+"M1"))
        for a,b in [("M1","M2"),("M2","B"),("M2","M3"),("B","M3"),
                    ("M2","M4"),("M3","M5"),("M4","M5"),("B","M5")]:
            if f+a in names and f+b in names:
                pairs.append((f+a,f+b))
        if f=="nn_":
            pairs.extend([("ridge_"+k, f+k) for k in ("M1","M2","M3","B")])
    pairs.extend([("ridge_M3","ridge_P_control"),("ridge_B","ridge_P_control"),
                  ("ridge_"+main,"ridge_status")])
    pairs.extend((x,"ridge_"+main) for x in sorted(names) if x.startswith("ridge_drop_"))
    for a,b in pairs:
        r = dict(reference=a,comparison=b)
        for field,s in [("brier",-1),("roc_auc",1),("average_precision",1),("log_loss",-1)]:
            d = s*(m.loc[b,field]-m.loc[a,field])
            require(np.isfinite(d).all() and len(d)==20, "Mismatched partitions")
            r.update({field+"_gain":d.mean(),field+"_split_sd":d.std(ddof=1),
                      field+"_improved":int((d>0).sum())})
        yield r


def strata(meta, pred):
    require(np.array_equal(pred.patient_id,np.tile(meta.index,20)) and
            np.array_equal(pred["repeat"],np.repeat(np.arange(20),len(meta))), "Mismatched IDs")
    labels = {"subtype":meta.subtype, "platform":meta.platform, "race":meta.race,
              "age":pd.cut(meta.age,[-np.inf,40,50,60,np.inf],right=False,
                           labels=["<40","40-49","50-59","60+"]).astype(object)}
    for axis, series in labels.items():
        for group, sample in meta.groupby(series.fillna("Missing").replace("", "Missing")):
            y = sample.pcr.to_numpy(float)
            # Do not export sparse demographic cells or infer equity from these estimates.
            if len(y)<30 or min(y.sum(),len(y)-y.sum())<5:
                continue
            for key in ["ridge_M2","ridge_M3","ridge_B","ridge_P_control"]:
                p = pred[key].to_numpy().reshape(20,len(meta))[:,meta.index.get_indexer(sample.index)]
                yield dict(axis=axis,group=group,model=key,n=len(y),events=int(y.sum()),
                           observed=y.mean(),predicted=p.mean(),gap=p.mean()-y.mean(),
                           brier=np.square(p-y).mean())


def main():
    m = read(DEST/"metrics.tsv")
    d = pd.DataFrame(effects(m))
    engine._save(d,"paired",DEST)
    meta, _, _ = load()
    sub = pd.DataFrame(strata(meta,read(DEST/"predictions.tsv")))
    engine._save(sub,"subgroups",DEST)
    print(d[["reference","comparison","roc_auc_gain","brier_gain","brier_improved"]].round(6).to_string(index=False))


if __name__=="__main__":
    main()
