"""Compare current outputs with the reviewed release. Never update the release here."""
import json
import numpy as np
import pandas as pd

from audit.atlas import require
from audit.snapshot import fingerprint
from phase3b.paths import EVIDENCE, OUT

EXTRACTED = ["wang_members.json","wang_counts.tsv.gz","wang_spots.tsv.gz","wang_genes.tsv",
             "wang_sections.tsv","fu_cells.tsv.gz","nuclei.json"]
TABLES = EXTRACTED+["specimens.tsv","supplement_sections.tsv","htan_screen.tsv",
                    "fu_screen.tsv","token_collisions.tsv"]
SUMMARIES = ["htan.json","fu.json","nuclei.json","identity.json","spatial.json"]


def validate(names):
    reference = json.loads((EVIDENCE/"fingerprints.json").read_text(encoding="utf8"))
    require(set(reference)==set(TABLES),"Inventory changed")
    for name in names:
        require(fingerprint(OUT/name)==reference[name], f"Changed table {name}. Review before continuing.")


def extraction():
    validate(EXTRACTED)


def check():
    validate(TABLES)
    for name in SUMMARIES:
        require(fingerprint(OUT/name)==fingerprint(EVIDENCE/name),f"Changed summary {name}")
    result = json.loads((OUT/"spatial.json").read_text())
    d = pd.read_csv(OUT/"specimens.tsv",sep="\t",dtype={"sample_id":str})
    ok = d.n_stroma.ge(10) & d.n_tumor.ge(10)
    require(d.sample_id.is_unique and d.section_id.is_unique and len(d)==94 and
            ok.equals(d.eligible) and ok.sum()==88 and
            (d.n_stroma+d.n_tumor+d.n_ties+d.n_mixed).eq(d.n_spots).all(), "Specimen flow")
    for name, rec in result["metrics"].items():
        key = name if name=="adjusted_nmf" else "delta_"+name
        x = d.loc[ok,key].dropna()
        require(len(x)==rec["n"] and (x>0).sum()==rec["positive"] and
                (x<0).sum()==rec["negative"],f"Direction check {key}")
        np.testing.assert_allclose(x.median(),rec["median"],atol=1e-10)
    require(result["sensitivity"]["subset_count"]==3917 and not result["verified_patient_key"],
            "Unresolved participant key")
    print("Verified Phase 3B tables, summaries, eligibility and specimen contrasts.")


if __name__=="__main__":
    check()
