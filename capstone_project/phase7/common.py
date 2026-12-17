"""Use the same cell groups and panel names across studies. Keep patient IDs within each study."""
from pathlib import Path
import pandas as pd
from audit.atlas import require

OUT = Path("work/phase7")
PUBLIC = Path("evidence/phase7")
LINEAGES = ("caf", "tnk", "b", "myeloid", "endo", "mural", "epithelial")
RESERVED = set("FAP LRRC15 ESR1 PGR ERBB2 AURKA BIRC5 CCNB1 MKI67 MYBL2 CD3D CD79A LST1 MS4A1 PTPRC TYROBP".split())


def load(name, root=OUT):
    return pd.read_csv(root / (name+".tsv"), sep="\t", float_precision="round_trip",
                       keep_default_na=False, na_values=[""])


def write(frame, name):
    require(len(frame) > 0 and frame.columns.is_unique, "Empty or duplicate columns")
    frame.to_csv(OUT/(name+".tsv"), sep="\t", float_format="%.15g", lineterminator="\n", index=False)


def check(frame):
    require(frame.gene.notna().all() and not set(frame.gene) & RESERVED and
            not frame.duplicated(["panel", "gene"]).any() and
            not frame.duplicated(["panel", "rank"]).any() and frame["rank"].ge(1).all(),
            "Reserved or invalid gene membership")
    return frame.sort_values(["panel", "rank"]).reset_index(drop=True)
