"""Audit study-local links, without constructing a pooled expression cohort."""
import json
import pandas as pd
from audit.atlas import require
from phase3b.paths import OUT
from phase3b.sources import write
from phase3b.fu import NUCLEAR
from phase3b.crosscheck import literal_collisions, references


def counts_check(frame, nuclei, published):
    """Compare exact aliases, not file order or patient labels truncated at a delimiter."""
    keys = frame[["sample","CCG_ID"]].rename(columns={"sample":"Sample_Short","CCG_ID":"Sample"})
    observed = nuclei[["Sample_Short","Sample"]].drop_duplicates()
    match = keys.merge(observed, on=["Sample_Short","Sample"], how="outer", indicator=True, validate="1:1")
    require(match._merge.eq("both").all() and keys.Sample.is_unique and keys.Sample_Short.is_unique,
            "Fu alias mismatch")
    annotations = pd.crosstab(nuclei.Sample_Short, nuclei.Lineage)
    coarse = published.copy()
    coarse["T"] = coarse.pop("CD4T") + coarse.pop("CD8T")
    coarse["Myeloid"] += coarse.pop("Macs")
    require(set(annotations.columns)==set(coarse.columns) and set(coarse.index)==set(annotations.index)
            and coarse.index.is_unique, "Lineage axes differ")
    require(annotations.eq(coarse.loc[annotations.index,annotations.columns]).all().all(),
            "Nucleus labels disagree with published cell counts")
    return int(annotations.size)


def check_links():
    fu = pd.read_csv(OUT/"fu_screen.tsv",sep="\t",keep_default_na=False)
    htan = pd.read_csv(OUT/"htan_screen.tsv",sep="\t",keep_default_na=False)
    cells = pd.read_csv(OUT/"fu_cells.tsv.gz",sep="\t",usecols=["cell_id","Sample_Short","Sample","Lineage"])
    require(cells.cell_id.is_unique and len(cells)==249379, "Unexpected nucleus inventory")
    published = pd.read_excel(NUCLEAR, sheet_name="E_Celltype").set_index("Sample").drop("Total")
    checks = counts_check(fu,cells,published)
    require(not fu.eligible.any() and not fu.direct_link.any(), "Review new explicit Fu links")
    require(not json.loads((OUT/"htan.json").read_text())["expression_pairing_authorized"],
            "Reassess HTAN data access")
    collisions = literal_collisions(references(),htan,fu)
    require([(x["against"],x["shared_literal_keys"]) for x in collisions]==[("qian_2020",14),("gao_2021",3)],
            "Review new cross-study label collisions")
    write(OUT/"identity.json", dict(raw_token_collisions=collisions, fu_verified_lineage_counts=checks,
        patient_identity_across_collections="unresolvable from local identifiers",
        cross_study_merges=0, new_pairs_admitted=0, wu_pairs=19, locked_trial=955))
