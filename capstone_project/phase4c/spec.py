"""Protocol locked before the additional I-SPY2 fits. No evaluation-based model selection."""
from pathlib import Path

ROOT = Path("work/phase4c")
PUBLIC = Path("evidence/phase4c")
FAMILIES = ("ridge", "xgb", "svm", "nn")
# C = clinical information including assigned arm. All scores use training-only moments.
BLOCKS = {
    "M1":"C", "A1":"CP", "A2":"CI", "A3":"CF", "A4":"CPI", "A5":"CPF",
    "A6":"CIF", "M2":"CPIF",
    "CR":"CR", "CPR":"CPR", "CIR":"CIR", "CFR":"CFR", "CPIR":"CPIR",
    "CPFR":"CPFR", "CIFR":"CIFR", "M3":"CPIFR",
    "R":"R", "tissue":"PIFR", "fixed":"CPIFB", "uniform":"CPIFU",
    "genes":"CPIFG", "genesOnly":"G", "products":"CPIFRX",
}
# X adds explicit R x P, R x I, R x F, jointly. The non-linear models can learn interactions.
SCORES = dict(P="proliferation", I="immune", F="fibroblast", R="nmf", B="fixed", U="equal20")
OLD = tuple(f"{f}_{v}" for f in FAMILIES[:3] for v in (*list(BLOCKS)[:8],"M3"))
ALL = tuple(f"{f}_{v}" for f in FAMILIES for v in BLOCKS if v!="products" or f=="ridge")
NEW = tuple(m for m in ALL if m not in OLD)
PAIRS = list(zip(list(BLOCKS)[:8], list(BLOCKS)[8:16], strict=True))
assert len(ALL)==89 and len(OLD)==27 and len(NEW)==62
