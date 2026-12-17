"""All 27 paired fits and the four paired ridge refits per bootstrap sample."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from audit.atlas import require
from phase4.design import FAMILIES, MAIN
from phase4b.ablation import VARIANTS, fit


OUT = Path("work/phase4b")
PUBLIC = Path("evidence/phase4b")
N_BOOT = 2000
RIDGE = ("M1","A4","M2","M3")
PAIRS = (("M1","M2"),("A4","M2"),("M2","M3"))
MEASURES = ("brier","roc_auc","average_precision","log_loss")
NAMES = [f+"_"+v for f in FAMILIES for v in VARIANTS]


def save(name, frame):
    frame.to_csv(OUT/(name+".tsv"),sep="\t",index=False,lineterminator="\n",float_format="%.15g")


def write(name,data):
    (OUT/(name+".json")).write_text(json.dumps(data,sort_keys=True,allow_nan=False,
                                    separators=(",",":"))+"\n",encoding="utf8")


def read(name,root=OUT):
    return pd.read_csv(root/(name+".tsv"),sep="\t",float_precision="round_trip",
                       dtype={"patient_id":str,"group":str})


def init(meta, raw, w, splits):
    global M,X,W,S,Y,G,TAGS
    M,X,W,S = meta,raw,w,splits
    Y = meta.pcr.to_numpy(dtype=int)
    G = meta.group.to_numpy(dtype=str)
    TAGS = np.unique(G,return_inverse=True)[1]
    require(len(S)==100 and len(Y)==955 and Y.sum()==307 and TAGS.max()==952,"Population changed")


def masked(y,tr,te):
    masked_y = np.full(len(y),-1,dtype=int)
    masked_y[tr] = y[tr]
    require(np.all(masked_y[te]==-1) and len(tr)+len(te)==len(y),"Outer labels exposed")
    return masked_y


def outer(k):
    rep,fold,seed,tr,te,inner = S[k]
    labels = masked(Y,tr,te)
    frame = pd.DataFrame(dict(repeat=rep,fold=fold,patient_id=M.index[te],prevalence=labels[tr].mean()))
    history = {}
    for fam in FAMILIES:
        for variant in VARIANTS:
            name = fam+"_"+variant
            pred,info = fit(X,labels,G,W,tr,te,inner,fam,variant,seed)
            require(np.all(labels[te]==-1),"Outcome mask was altered")
            info["masked_test_count"] = int(np.count_nonzero(labels[te]==-1))
            history[name] = info
            frame[name] = pred
            if k==0 and variant=="A4":
                # Check dependence on other evaluation rows for a new feature subset.
                other = X.copy()
                other.loc[M.index[te[1:]],W.index] += 100.
                new,trace = fit(other,labels,G,W,tr,te,inner,fam,variant,seed)
                np.testing.assert_allclose(new[0],pred[0],rtol=1e-10,atol=1e-12)
                require(trace["grid"]==info["grid"] and trace["chosen"]==info["chosen"],
                        "Other test measurements changed tuning")
    return f"{rep}_{fold}",frame,history


def predictions(pool,meta):
    dfs,history = [],{}
    for key,frame,h in pool.map(outer,range(100)):
        dfs.append(frame)
        history[key] = h
        if len(dfs)%5==0:
            print(f"Completed {len(dfs)//5}/20 repeats across all 27 feature-family combinations",flush=True)
    pred = pd.concat(dfs,ignore_index=True).sort_values(["repeat","patient_id"]).reset_index(drop=True)
    for r,block in pred.groupby("repeat"):
        require(block.patient_id.tolist()==meta.index.tolist() and
                np.isfinite(block[NAMES].to_numpy()).all(),f"Invalid repeat {r}")
    save("predictions",pred)
    write("history",history)
    check_previous()


def check_previous():
    previous = read("predictions",Path("work/phase4"))
    new = read("predictions")
    fields = ["repeat","fold","patient_id","prevalence"]+MAIN
    pd.testing.assert_frame_equal(previous[fields].reset_index(drop=True),
        new.loc[new["repeat"]<3,fields].reset_index(drop=True),check_exact=True)
    print("Original three repeats match exactly for all nine models.",flush=True)


def losses(y,p):
    """Metrics on the sampled evaluation roster, including all multiplicities."""
    q = np.clip(p,1e-8,1-1e-8)
    return dict(brier=float(np.mean((p-y)**2)),roc_auc=float(roc_auc_score(y,p)),
                average_precision=float(average_precision_score(y,p)),
                log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))))


def gain(a,b,measure):
    return a-b if measure in ("brier","log_loss") else b-a


def resample(tags,draw):
    count = int(tags.max()+1)
    rng = np.random.default_rng(490000+draw)
    freq = np.bincount(rng.integers(count,size=count),minlength=count)
    return freq[tags],int(np.count_nonzero(freq))


def refit(draw):
    freq,nonzero = resample(TAGS,draw)
    # Every copy of a group has its original fold. No near-identical copies cross a split.
    pred = {v:np.full(len(Y),np.nan) for v in RIDGE}
    choices = {v:[] for v in RIDGE}
    for rep,fold,seed,tr,te,inner in S[:5]:
        require(rep==0,"Bootstrap fold changed")
        labels = masked(Y,tr,te)
        for v in RIDGE:
            p,info = fit(X,labels,G,W,tr,te,inner,"ridge",v,seed,mult=freq)
            require(info["train_frequency"]==freq[tr].sum(),"Incorrect training frequency")
            pred[v][te] = p
            choices[v].append(str(info["chosen_index"]))
    idx = np.repeat(np.arange(len(Y)),freq)
    row = dict(draw=draw,groups_nonzero=nonzero,patients=len(idx),events=int(Y[idx].sum()))
    for v,p in pred.items():
        require(np.isfinite(p).all(),"Incomplete bootstrap coverage")
        row.update({v+"_"+k:s for k,s in losses(Y[idx],p[idx]).items()})
        row[v+"_tuning"] = "c"+"".join(choices[v])
    row["gain"] = float(np.average((pred["M2"]-Y)**2-(pred["M3"]-Y)**2,weights=freq))
    return row


def check_boot():
    b = read("refits")
    old = read("refits",Path("work/phase4"))
    require(b.draw.tolist()==list(range(N_BOOT)) and len(old)==500,"Wrong draws")
    pd.testing.assert_frame_equal(old,b.loc[:499,old.columns],check_exact=True)
    np.testing.assert_allclose(b.gain,b.M2_brier-b.M3_brier,atol=3e-14,rtol=0)
    print("Original 500 refits matched exactly. Checked all paired Brier gains.",flush=True)


def refits(pool):
    records = []
    for row in pool.map(refit,range(N_BOOT),chunksize=3):
        records.append(row)
        if len(records)%100==0:
            print(f"{len(records)}/{N_BOOT} paired bootstrap draws complete",flush=True)
    save("refits",pd.DataFrame(records))
    check_boot()


def run(meta,x,w,splits,jobs,steps):
    with ProcessPoolExecutor(max_workers=jobs,initializer=init,initargs=(meta,x,w,splits)) as pool:
        if "refits" in steps:
            refits(pool)
        if "main" in steps:
            predictions(pool,meta)
