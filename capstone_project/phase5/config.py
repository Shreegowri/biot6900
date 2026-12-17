"""Fixed numerical choices. The analysis lock fingerprints this file before endpoint linkage."""
from pathlib import Path

OUT = Path("work/phase5")
PUBLIC = Path("evidence/phase5")
COHORTS = ("preop","control","mixed")
# Patients, pCR, resampling groups. Trial counts apply only to the compatible stratum.
COUNTS = {"preop":(287,52,287),"control":(176,31,175),"mixed":(178,41,178)}
MISSING = ("COL12A1","CTHRC1","MALAT1")
X_ONLY = ("MS4A1","LST1")
C = .1
SEEDS = tuple(50731+83*i for i in range(20))
B = 2000
P,I,F = "proliferation","immune","fibroblast"
MODELS = {
    "HR":(), "PI":(P,I), "PF":(P,F), "R2":(P,I,F), "R3":(P,I,F,"nmf17"),
    "fixed":(P,I,F,"fixed12"), "R2x":(P,"immune4",F), "R3x":(P,"immune4",F,"nmf17"),
    "R2L":(P,I,"no_lum"), "R3L":(P,I,"no_lum","nmf17")
}
PAIRS = [("R2","R3"),("HR","R2"),("PF","R2"),("PI","R2"),("R2","fixed"),
         ("PF","R2x"),("R2x","R3x"),("R2L","R3L")]
BOOT_MODELS = ("HR","PF","R2","R3")
MEASURES = ("brier","roc_auc","average_precision","log_loss")
