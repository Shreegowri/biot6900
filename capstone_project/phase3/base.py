"""Read original Wu releases. Require exact observation / gene identity, then apply frozen scores."""
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import pandas as pd

from audit.atlas import require
from audit.fetch import verify
from audit import wu
from audit.snapshot import fingerprint
from phase2.input import table
from phase2.bridge import MARKERS, CANDIDATES
from phase2.verify import REFERENCE

OUT=Path("work/phase3")
TARGETS=["FAP","LRRC15"]
COMPARTMENTS=["cells","bulk","spots","samples","sections"]


def frozen_file(name):
    p=REFERENCE/name
    expected=json.loads((REFERENCE/"fingerprints.json").read_text(encoding="utf8"))
    require(fingerprint(p)==expected["primary/"+name], "Changed candidate release: "+name)
    return pd.read_csv(p,sep="\t",keep_default_na=False)


def panels():
    release=frozen_file("nmf_weights.tsv")
    features=frozen_file("bridge_features.tsv")
    w=release.set_index("symbol").weight
    require(w.index.is_unique and len(w)==20 and np.isclose(w.sum(),1) and w.gt(0).all(), "Invalid panel")
    pan=CANDIDATES["general_fibroblast"]
    def equal(items):
        return pd.Series(1./len(items),index=list(items),dtype=float)
    scores={"nmf_score":w,"marker_score":equal(MARKERS),"pan_score":equal(pan),
            "pan_no_lum_score":equal([k for k in pan if k!="LUM"])}
    for score,panel in zip(scores,["nmf_candidate","fixed_marker","general_fibroblast"]):
        require(features.loc[features.panel.eq(panel),"gene"].tolist()==list(scores[score].index),
                "Changed panel "+panel)
    genes=sorted(set().union(*(set(w.index) for w in scores.values())))
    require(not set(genes).intersection(TARGETS),"Target used as predictor")
    return scores,genes+TARGETS


def metadata(name, gz=False):
    key=f"wu/{name}.tsv"+(".gz" if gz else "")
    t=table(key)
    numeric={"nCount_RNA","nFeature_RNA","percent.mito","matrix_counts","matrix_features",
             "matrix_column","n_cells","n_caf","array_col","array_row","pxl_row_in_fullres",
             "pxl_col_in_fullres","in_tissue","filtered_spots","count_matches","feature_matches",
             "genes","all_positions","on_tissue_not_in_filtered_matrix","off_tissue_in_filtered_matrix",
             "missing_pathology","stroma_only","invasive_including_mixed","bulk_column"}
    for c in t:
        if set(t[c]) <= {"True","False"}:
            t[c]=t[c].eq("True")
        elif c in numeric or (name=="sections" and c=="on_tissue_with_label"):
            t[c]=pd.to_numeric(t[c].replace("",np.nan),errors="raise")
    return t


def mapped(assay,genes):
    d=table(f"crosswalk/wu_{assay}_features.tsv.gz")
    key=d.loc[d.one_to_one.eq("True") & d.reference_symbol.isin(genes)].set_index("reference_symbol")
    require(key.index.is_unique and set(key.index)==set(genes) and key.source_symbol.is_unique,
            "Missing or ambiguous feature in "+assay)
    return list(key.loc[genes,"source_symbol"])


def compute(x,totals,weights):
    require(x.columns.is_unique and np.isfinite(x.values).all() and (x.values>=0).all(),"Invalid counts")
    require(all(not set(w.index)&set(TARGETS) for w in weights.values()),"Target leakage")
    depth=np.asarray(totals,dtype=np.float64)-x[TARGETS].sum(axis=1).to_numpy()
    require(np.isfinite(depth).all() and np.all(depth>0) and np.all(x.sum(axis=1)<=np.asarray(totals)+1e-6),
            "Invalid total or target-free denominator")
    norm=np.log1p(x.mul(10000/depth,axis=0))
    out=pd.DataFrame({"depth":depth},index=x.index)
    for name,w in weights.items():
        require(w.index.is_unique and np.isclose(w.sum(),1) and w.gt(0).all(),"Invalid score weights")
        # Fixed summation order avoids numerical variation with BLAS thread count.
        out[name]=(norm.loc[:,w.index].to_numpy()*w.to_numpy()).sum(axis=1)
    for name in TARGETS:
        out[name+"_counts"]=x[name]
        out[name]=norm[name]
    require(np.isfinite(out.values).all(),"Nonfinite measurement")
    return out


def stream_counts(file, rows, cols, which, chunk_size=8*1024*1024):
    """Reconstruct selected genes, verifying every coordinate in the locked sparse input."""
    require(file.readline().split()==b"%%MatrixMarket matrix coordinate integer general".split(),"Header")
    line=file.readline()
    while line.startswith(b"%"):
        line=file.readline()
    r,c,nnz=map(int,line.split())
    require((r,c)==(rows,cols) and min(which)>=0 and max(which)<r and len(set(which))==len(which),
            "Invalid matrix axes")
    keys=np.full(r,-1,dtype=int)
    keys[which]=np.arange(len(which))
    values=np.zeros((cols,len(which)),dtype=np.int64)
    total=np.zeros(cols,dtype=np.int64)
    detected=np.zeros(cols,dtype=np.int64)
    seen,last=0,-1
    while chunk:=file.read(chunk_size):
        if not chunk.endswith(b"\n"):
            chunk+=file.readline()
        data=pd.read_csv(io.BytesIO(chunk),sep=" ",header=None,dtype=np.int64).to_numpy()
        require(data.shape[1]==3,"Invalid record")
        i,j,x=data.T
        require(i.min()>0 and j.min()>0 and i.max()<=r and j.max()<=c and x.min()>0
                and int(x.max())*len(x)<2**53,"Invalid coordinate")
        index=(j-1)*r+i
        require(index[0]>last and (index[1:]>index[:-1]).all(),"Repeated or reordered entries")
        last=index[-1]
        seen+=len(x)
        total+=np.bincount(j-1,weights=x,minlength=c).astype("int64")
        detected+=np.bincount(j-1,minlength=c)
        col=keys[i-1]
        mask=col>=0
        values[j[mask]-1,col[mask]]=x[mask]
    require(seen==nnz,"Wrong number of coordinates")
    return values,total,detected


def extract_sparse(assay,obs,features,weights,genes):
    spatial=assay=="spatial"
    orig=mapped(assay,genes)
    blocks={s:{} for s in (obs.section_id.unique() if spatial else ["sc"])}
    label="spot_barcode" if spatial else "cell_id"
    fields=["features.tsv","barcodes.tsv","matrix.mtx"] if spatial else [
        "count_matrix_genes.tsv","count_matrix_barcodes.tsv","count_matrix_sparse.mtx"]
    with tarfile.open(wu.RAW/("filtered_count_matrices.tar.gz" if spatial else wu.SC),"r:gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            if spatial:
                match=re.fullmatch(r"filtered_count_matrices/(\w+)_filtered_count_matrix/(.*)\.gz",m.name)
                require(match is not None,"Unknown section path")
                section,name=match.groups()
                require(section in blocks,"Unknown section")
            else:
                section,name="sc",Path(m.name).name
                if name=="metadata.csv":
                    continue
            require(name in fields and name not in blocks[section],"Unknown or repeated member")
            data=blocks[section]
            stream=tar.extractfile(m)
            if name==fields[2]:
                meta=obs.loc[obs.section_id.eq(section)] if spatial else obs
                var=features.loc[features.section_id.eq(section)] if spatial else features
                axis=pd.Index(var.symbol)
                require(axis.is_unique and np.array_equal(var.matrix_row.astype(int),np.arange(1,len(var)+1)),
                        "Gene key mismatch")
                ix=axis.get_indexer(orig)
                values,total,detected=stream_counts(stream,len(var),len(meta),ix)
                require(np.array_equal(total,meta.matrix_counts) and np.array_equal(detected,meta.matrix_features)
                        and np.array_equal(meta.matrix_column,np.arange(1,len(meta)+1)),"Column mismatch")
                expected=var.iloc[ix]["detected_spots" if spatial else "sc_detected_cells"].astype(int)
                require(np.array_equal(np.count_nonzero(values,axis=0),expected),"Detection mismatch")
                data[name]=compute(pd.DataFrame(values,index=meta.index,columns=genes),total,weights)
                print(f"{section} verified {len(meta)} columns",flush=True)
            else:
                data[name]=wu.read_ids(stream,name)
    outputs=[]
    for key,data in blocks.items():
        meta=obs.loc[obs.section_id.eq(key)] if spatial else obs
        var=features.loc[features.section_id.eq(key)] if spatial else features
        require(data[fields[0]].equals(pd.Index(var.symbol)) and
                data[fields[1]].equals(pd.Index(meta[label])), "Changed source IDs or order")
        outputs.append(data[fields[2]])
    out=obs.join(pd.concat(outputs),validate="1:1")
    require(out.depth.notna().all(),"Missing measurements")
    return out

def save(frame,name):
    require(name in COMPARTMENTS,"Unknown assay")
    frame.to_csv(OUT/f"base_{name}.tsv.gz",index=False,sep="\t",lineterminator="\n",
                 compression={"method":"gzip","mtime":0,"compresslevel":3})


def load(name):
    require(name in COMPARTMENTS,"Unknown Wu measurement")
    f=OUT/f"base_{name}.tsv.gz"
    expected=json.loads((OUT/"base.json").read_text(encoding="utf8"))["tables"][name]
    require(fingerprint(f)==expected,"Wu measurement changed")
    ids=["section_id","sample_id","overlap_sample_id","case_id","cell_id","barcode","spot_barcode"]
    return pd.read_csv(f,sep="\t",keep_default_na=False,dtype={k:str for k in ids},
                       float_precision="round_trip")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    verify(["wu"],online=False)
    weights,genes=panels()
    samples=metadata("samples")
    sections=metadata("sections")
    require(samples.case_id.is_unique and samples.sample_id.is_unique and len(samples)==26
            and samples.treatment_status.eq("Naïve").sum()==21 and samples.naive_paired.sum()==19,
            "Wrong patient denominator")
    require(len(sections)==6 and sections.section_id.is_unique,"Wrong sections")
    save(samples,"samples")
    save(sections,"sections")
    raw=wu.read_bulk(wu.RAW)
    expected=samples[samples.bulk_matched].sort_values("bulk_column")
    require(raw.columns.equals(pd.Index(expected.sample_id))
            and raw.index.equals(pd.Index(table("wu/bulk_genes.tsv.gz").symbol)), "Bulk axis mismatch")
    vals=raw.loc[mapped("bulk",genes)].T
    vals.columns=genes
    bulk=compute(vals,raw.sum(axis=0).to_numpy(),weights)
    bulk.index.name="sample_id"
    save(bulk.reset_index(),"bulk")
    cells=extract_sparse("sc",metadata("cells",True),table("wu/genes.tsv"),weights,genes)
    cells["is_caf"]=cells.celltype_major.eq("CAFs")
    audit=cells.groupby("sample_id").is_caf.agg(["size","sum"])
    require(not cells.cell_id.duplicated().any() and
            np.array_equal(audit.loc[samples.sample_id].to_numpy(),samples[["n_cells","n_caf"]].to_numpy()),
            "Wrong CAF counts")
    save(cells,"cells")
    spots=extract_sparse("spatial",metadata("spots",True),table("wu/spatial_genes.tsv.gz"),weights,genes)
    require(not spots.duplicated(["section_id","spot_barcode"]).any() and
            spots.on_tissue_with_label.sum()==15599,"Spatial key mismatch")
    save(spots,"spots")
    report={"score_genes":genes,"samples":len(samples),"sections":len(sections),
            "cells":len(cells),"spots":len(spots),"bulk":len(bulk),
            "tables":{k:fingerprint(OUT/f"base_{k}.tsv.gz") for k in COMPARTMENTS}}
    (OUT/"base.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print("Wu raw axes and measurement tables validated")


if __name__=="__main__":
    main()
