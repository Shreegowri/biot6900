"""Design checks before any fit. All indices refer to the frozen patient order."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from audit.atlas import require
from audit.precision import logistic_plan
from phase3.trial import require_partition

OUT = Path("work/phase4")
PUBLIC = Path("evidence/phase4")
SEEDS = (40171, 40223, 40357)
BOOT = 500
FAMILIES = ("ridge","xgb","svm")
VARIANTS = ("M1","M2","M3")
MAIN = [f+"_"+v for f in FAMILIES for v in VARIANTS]


def write(name, data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n",encoding="utf8")


def save(name, table):
    OUT.mkdir(parents=True,exist_ok=True)
    table.to_csv(OUT/name,sep="\t",lineterminator="\n",float_format="%.15g",index=False)


def planning(meta):
    require(len(meta)==955 and meta.index.is_unique and meta.group.nunique()==953
            and meta.pcr.isin([0,1]).all() and meta.pcr.sum()==307, "Cohort or response changed")
    freq = meta.pcr.mean()
    sizes = {str(r):logistic_plan(freq,16,r) for r in (.10,.15,.20)}
    # Planning approximation on the difference of loss means, not patient data.
    # A hypothetical SD of .20 for individual squared losses and equal variances.
    sim = []
    rng = np.random.default_rng(44001)
    for rho in [.80,.95,.99]:
        se = .20*np.sqrt(2*(1-rho)/len(meta))
        noise = rng.normal(0,se,50000)
        for delta in (0,.002,.005,.01):
            sim.append(dict(assumed_error_correlation=rho, assumed_gain=delta,
                            approx_95_half_width=1.96*se,
                            simulated_fraction_lower_limit_above_zero=float(np.mean(delta+noise>1.96*se))))
    write("planning.json",dict(n=len(meta),positive=int(meta.pcr.sum()),negative=int(len(meta)-meta.pcr.sum()),
        prevalence=freq, logistic_16_slopes=sizes, scenarios=sim,
        warning="Synthetic normal approximations for paired mean loss, independent patients, SD .20 per loss. "
                "No fitted results. Omits split, refitting and cluster uncertainty."))


def allocate(meta, eligible, n, seed):
    """Greedy minimization of weighted squared imbalance. Never touches molecular values."""
    sub = meta.iloc[eligible]
    require(sub.index.is_unique and sub.group.notna().all() and sub.group.nunique()>=n, "Too few groups")
    groups, levels = pd.factorize(sub.group,sort=True)
    y = sub.pcr.astype(str)
    fields = [y, sub.subtype, sub.arm, sub.platform, sub.subtype+"|"+y, sub.arm+"|"+y]
    columns = [np.ones((len(sub),1))*3.]
    for field, weight in zip(fields,[2.,1.,1.,.8,1.,.8],strict=True):
        columns.append(pd.get_dummies(field,dtype=float).to_numpy()*weight)
    features = np.column_stack(columns)
    by_group = np.zeros((len(levels),features.shape[1]))
    np.add.at(by_group,groups,features)
    rng = np.random.default_rng(seed)
    # Place related pairs first. Penalize overfilled strata, with seeded tie breaking.
    order = np.argsort(-by_group[:,0]+rng.random(len(levels)),kind="stable")
    loads = np.zeros((n,by_group.shape[1]))
    labels = np.empty(len(levels),int)
    for k in order:
        f = int(np.argmin(loads @ by_group[k] + rng.random(n)*1e-7))
        labels[k] = f
        loads[f] += by_group[k]
    return labels[groups]


def check(meta, tr, va, parent):
    require_partition(meta.index[tr],meta.index[va],meta.index[parent])
    require(not set(meta.group.iloc[tr]).intersection(meta.group.iloc[va]), "Group crosses fold")
    require(meta.pcr.iloc[tr].nunique()==2 and meta.pcr.iloc[va].nunique()==2, "One-class fold")


def parts(meta, parent, n, seed):
    val = allocate(meta,parent,n,seed)
    pairs = [(parent[val!=j],parent[val==j]) for j in range(n)]
    for tr,va in pairs:
        check(meta,tr,va,parent)
    require(np.array_equal(np.sort(np.concatenate([v for _,v in pairs])), np.sort(parent)), "Incomplete coverage")
    return pairs


def design(meta):
    outer = []
    idx = np.arange(len(meta))
    for rep,seed in enumerate(SEEDS):
        for fold,(tr,te) in enumerate(parts(meta,idx,5,seed)):
            key = seed*100+fold*10
            inner = parts(meta,tr,4,key+1)
            outer.append((rep,fold,key,tr,te,inner))
    return outer


def record(meta, splits):
    rows, details = [], []
    for rep,fold,key,tr,te,inner in splits:
        labels = np.full(len(meta),-1,int)
        for j,(_,v) in enumerate(inner):
            labels[v] = j
        require(np.array_equal(np.where(labels==-1)[0],te), "Outer record changed")
        rows.append(pd.DataFrame(dict(patient_id=meta.index,group=meta.group,repeat=rep,fold=fold,
                                      inner=labels,seed=key)).reset_index(drop=True))
        for inner_id,(train,test) in enumerate([(tr,te),*inner],start=-1):
            v = meta.iloc[test]
            require(v.arm.nunique()==10 and v.subtype.nunique()==4 and v.platform.nunique()==2,
                    "Missing stratum in main validation folds")
            details.append(dict(repeat=rep,fold=fold,inner=inner_id,seed=key,n_train=len(train),
                    train_pcr=int(meta.iloc[train].pcr.sum()), n_eval=len(v),eval_pcr=int(v.pcr.sum()),
                    eval_arms=v.arm.nunique(), min_arm_n=int(v.arm.value_counts().min()),
                    eval_subtypes=v.subtype.nunique(),eval_platforms=v.platform.nunique(),
                    eval_groups=v.group.nunique()))
    save("splits.tsv",pd.concat(rows,ignore_index=True))
    save("folds.tsv",pd.DataFrame(details))


def prepare():
    from phase4.features import load
    meta, _, _ = load()
    planning(meta)
    splits = design(meta)
    record(meta,splits)
    print("Verified 955 participants, 307 responses, 953 groups, 15 outer and 60 inner splits.")


if __name__=="__main__":
    prepare()
