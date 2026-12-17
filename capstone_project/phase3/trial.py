"""Create the sole eligible I-SPY2 population. Never change raw records or previous audits."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit.atlas import require
from audit.fetch import verify, RAW, manifest
from audit.snapshot import fingerprint
from phase2.input import table
from phase3.base import OUT, frozen_file

PANELS=("proliferation","immune","general_fibroblast","nmf_candidate")
COLUMNS=["patient_id","profile_id","gsm","column","platform","hr","her2","mp","arm"]
LOCK=Path("evidence/phase3/trial_lock.json")
TRIAL=OUT/"trial"


def select(rows, matrix, genes):
    """Return complete patients and a matrix in that same order. Outcome is not consulted."""
    require(rows.patient_id.is_unique and rows.profile_id.is_unique and rows.gsm.is_unique
            and not rows[["patient_id","profile_id","gsm"]].eq("").any().any(), "Repeated or missing unit")
    require(matrix.index.is_unique and matrix.columns.is_unique and set(rows.profile_id)==set(matrix.index),
            "Profile mismatch")
    require(len(set(genes))==len(genes) and set(genes)<=set(matrix.columns),"Invalid required features")
    aligned=matrix.loc[rows.profile_id]
    require(not np.isinf(aligned.to_numpy()).any(),"Infinite measurements")
    # Project decision: permanently exclude the 32 profiles missing any required M2/M3
    # measurement. Every subsequent I-SPY2 analysis, fit, tuning split, evaluation and
    # sensitivity analysis must start from the identical 955 patients, including M1.
    keep=aligned.loc[:,genes].notna().all(axis=1).to_numpy()
    selected=rows.loc[keep].sort_values("patient_id").reset_index(drop=True)
    x=aligned.loc[selected.profile_id].copy()
    x.index=pd.Index(selected.patient_id,name="patient_id")
    return selected,x


def trial_matrix(profiles, names):
    key, = [k for k in manifest(["ispy"]) if "geneLevel" in k]
    with gzip.open(RAW/key,"rt",encoding="utf8",newline="") as f:
        lines=csv.reader(f,delimiter="\t")
        header=pd.Index(next(lines))
        idx=header.get_indexer(profiles.profile_id)
        require(header.is_unique and len(header)==988 and np.array_equal(idx+1,profiles.column.astype(int)),
                "Primary profile order mismatch")
        values={}
        for row in lines:
            if row[0] in names:
                require(len(row)==len(header)+1 and row[0] not in values,"Duplicate or malformed trial feature")
                values[row[0]]=np.array([np.nan if x=="NA" else float(x) for x in row[1:]])[idx]
    require(set(values)==set(names),"Absent assay feature")
    return pd.DataFrame(values,index=profiles.profile_id).rename(columns=names).sort_index(axis=1)


def check_release(rows,x):
    require(len(rows)==len(x)==955 and rows.patient_id.is_unique and rows.profile_id.is_unique
            and rows.gsm.is_unique and x.index.equals(pd.Index(rows.patient_id))
            and np.isfinite(x.values).all() and x.columns.is_unique and x.shape[1]==38,
            "Cohort must contain exactly the frozen 955 complete cases and 38 measured genes")
    require(rows[["hr","her2","mp"]].isin(["0","1"]).all().all() and rows.arm.ne("").all(),
            "Missing baseline characteristic")


def lock_details(rows,x):
    check_release(rows,x)
    identity=rows[["patient_id","profile_id","gsm"]].to_csv(sep="\t",index=False,lineterminator="\n")
    return {"patients":len(rows),"profiles":rows.profile_id.nunique(),"clinical_models":["M1","M2","M3"],
            "identity_sha256":hashlib.sha256(identity.encode("utf8")).hexdigest(),
            "required_panels":list(PANELS),"distinct_required_genes":36,"retained_genes":list(x.columns),
            "baseline_excluded":32,"assays":{f:fingerprint(TRIAL/f)
                          for f in ("participants.tsv","expression.tsv.gz")}}


def cohort():
    """Only allowed trial starting point. No outcomes in the returned tables."""
    rows=pd.read_csv(TRIAL/"participants.tsv",dtype=str,keep_default_na=False,sep="\t")
    x=pd.read_csv(TRIAL/"expression.tsv.gz",dtype={"patient_id":str},sep="\t",float_precision="round_trip")
    x=x.set_index("patient_id")
    require(lock_details(rows,x)==json.loads(LOCK.read_text(encoding="utf8")),
            "Frozen cohort changed. Stop before analysis.")
    return rows.set_index("patient_id"),x


def require_partition(train, test, eligible):
    """Validate a full outer training/test split or an inner split restricted to training IDs."""
    left,right,allowed=[pd.Index(ids,dtype=object) for ids in (train,test,eligible)]
    require(all(i.is_unique and not i.empty and not i.hasnans for i in [left,right,allowed])
            and not len(left.intersection(right)) and set(left)|set(right)==set(allowed),
            "Invalid patient partition")


def build():
    verify(["ispy"],online=False)
    rows=table("ispy/patients.tsv",COLUMNS+["primary"])
    require(len(rows)==987 and rows.primary.eq("True").all(),"Audit mismatch")
    features=frozen_file("bridge_features.tsv")
    require(features.trial_unique.all(),"Unavailable gene")
    unique=features[["source_symbol","gene"]].drop_duplicates()
    require(unique.gene.is_unique and unique.source_symbol.is_unique,"Ambiguous symbol mapping")
    source=dict(zip(unique.source_symbol,unique.gene))
    genes=sorted(set(features.loc[features.panel.isin(PANELS),"gene"]))
    require(len(genes)==36,"Changed required panel")
    x=trial_matrix(rows,source)
    for item in features.itertuples():
        require(int(x[item.gene].isna().sum())==int(item.trial_missing),"Missingness changed")
    included,matrix=select(rows[COLUMNS],x,genes)
    check_release(included,matrix)
    TRIAL.mkdir(exist_ok=True,parents=True)
    included.to_csv(TRIAL/"participants.tsv",sep="\t",index=False,lineterminator="\n")
    matrix.to_csv(TRIAL/"expression.tsv.gz",sep="\t",lineterminator="\n",
                  compression={"method":"gzip","mtime":0})
    receipt=lock_details(included,matrix)
    (OUT/"trial.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf8")
    return receipt


def main():
    build()
    cohort()
    print("Locked 955 patients for all further I-SPY2 work. No response values loaded.")


if __name__=="__main__":
    main()
