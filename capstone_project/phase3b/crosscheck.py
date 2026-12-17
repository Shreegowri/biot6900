"""Independent cross-check of the Bordet study supplements against deposited counts."""
import io
import tarfile

import numpy as np
import pandas as pd
import rdata

from audit.atlas import require
from phase3b.paths import OUT, RAW
from phase3b.sources import write


def reconcile(ids, qc):
    """Reject a wrong assignment even if the totals and unique specimen sets match."""
    require(ids.index.is_unique and qc.index.is_unique and set(ids.index) == set(qc.index),
            "Non-bijective subarray roster")
    require(ids.id.astype(str).eq(qc.loc[ids.index,"sample_id"]).all(),
            "Section to specimen conflict with supplement")
    require(ids.groupby("id").hasAnnot.sum().eq(1).all(), "Require one pathologist section")
    return qc.join(ids[["hasAnnot"]], validate="one_to_one")


def references():
    with tarfile.open(RAW/"wang_Clinical.tar") as tar:
        def member(name):
            return io.BytesIO(tar.extractfile("Clinical/"+name).read())
        ids = rdata.read_rds(member("ids.RDS"))
        released = pd.read_excel(member("Clinical.xlsx"), usecols=["ST_TNBC_ID"], dtype=str)
    supp = pd.read_excel(RAW/"MOESM3.xlsx", usecols=["ST_TNBC_ID"], dtype=str)
    area = pd.read_excel(RAW/"MOESM5.xlsx", header=1, nrows=94, dtype={"ST_TNBC_ID":str})
    specimens = {str(n) for n in range(1,97)} - {"17","18"}
    for table in [released,supp,area]:
        require(table.ST_TNBC_ID.is_unique and set(table.ST_TNBC_ID) == specimens,
                "Specimen roster mismatch between independent source tables")
    np.testing.assert_allclose(area["Total stroma (%) (4)"],
        area["Stroma (%) (2)"]+area["Acellular stroma (%) (3)"], atol=1e-9)
    b = pd.read_excel(RAW/"MOESM4.xlsx", header=1, nrows=281, na_values="na")
    require(b.ST_TNBC_ID.str.fullmatch(r"TNBC[1-9]\d*").all(), "Malformed specimen key")
    b["ST_TNBC_ID"] = b.ST_TNBC_ID.str.removeprefix("TNBC")
    b.columns = ["sample_id","section_id","spots","UMIs","median","min","max"]
    require(set(b.sample_id)==specimens and len(b)==281, "Wrong QC specimen set")
    refs = reconcile(ids,b.set_index("section_id"))
    require(set(refs.index[refs.isna().any(axis=1)]) == {"CN17_E2"} and
            not refs.loc["CN17_E2","hasAnnot"] and
            refs.loc["CN17_E2",["spots","UMIs","median","min","max"]].isna().all(),
            "Re-evaluate missing QC section")
    # Capital ID originates in the plate labels. Do not use it to remap samples.
    conflicts = ids.ID.str.removeprefix("Sample").str.strip() != ids.id
    require(set(ids.index[conflicts])=={"CN2_E2","CN2_C2"}, "Review changed source label conflicts")
    refs.to_csv(OUT/"supplement_sections.tsv", sep="\t")
    return refs


def check_counts(spots, refs):
    require(spots.spot_id.is_unique and len(spots)>0 and spots.total.gt(500).all(),
            "Repeated spots or unexpected counts")
    valid = refs[refs.spots.notna()].sort_index()
    require(set(spots.section_id)==set(valid.index) and
            spots.section_id.map(valid.sample_id).eq(spots.sample_id).all(),
            "Count input misassigned to specimen")
    tab = spots.groupby("section_id").agg(spots=("total","size"), UMIs=("total","sum"),
            median=("genes_detected","median"), min=("genes_detected","min"), max=("genes_detected","max"))
    np.testing.assert_array_equal(tab.to_numpy(),valid[tab.columns].to_numpy())
    return {"specimens":int(valid.sample_id.nunique()), "registered_sections":len(refs),
            "sections_with_counts":len(tab), "spots":len(spots), "UMIs":int(spots.total.sum()),
            "direct_sections":int(valid.hasAnnot.sum()), "unlinked_repeat_specimens":2,
            "plate_labels_disagree":2, "section_qc_fields_verified":int(tab.size)}


def literal_collisions(refs, htan, fu):
    """Collision diagnostics only. Equality of local tokens never establishes identity."""
    atlas = pd.read_csv("data/derived/atlas/timing.tsv", sep="\t", dtype=str, keep_default_na=False)
    def column(path, name):
        return set(pd.read_csv(path, sep="\t", dtype=str, usecols=[name], keep_default_na=False)[name])
    prior = {name:set(x.source_id) for name,x in atlas.groupby("batch")}
    prior["Wu original spatial"] = column("work/phase3/base_sections.tsv.gz","section_id")
    prior["Wu original paired"] = column("work/phase3/paired_tumors.tsv","sample_id")
    prior["I-SPY2 locked"] = column("work/phase3/trial/participants.tsv","patient_id")
    prior["Hatzis audit"] = column("data/derived/hatzis/patients.tsv","patient_id")
    require(len(prior["I-SPY2 locked"]) == 955 and len(prior["Wu original paired"]) == 19,
            "Prior analysis population changed")
    candidates = {"Bordet specimen":set(refs.sample_id),
                  "Bordet printed specimen":{"TNBC"+x for x in refs.sample_id},
                  "Bordet subarray":set(refs.index),
                  "WUSTL specimen":set(htan.Sample_ID), "WUSTL case":set(htan.Case),
                  "Fu case":set(fu.Patient), "Fu sample":set(fu["sample"])}
    output = []
    for cohort, vals in candidates.items():
        for name, original in prior.items():
            output.append({"source":cohort, "against":name, "source_distinct":len(vals),
                           "against_distinct":len(original), "shared_literal_keys":len(vals & original)})
        prior[cohort] = vals
    result = pd.DataFrame(output)
    result.to_csv(OUT/"token_collisions.tsv", sep="\t", index=False)
    return result.loc[result.shared_literal_keys.gt(0)].to_dict(orient="records")
