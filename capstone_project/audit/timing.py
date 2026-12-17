"""Resolve pretreatment status and screen for library overlap after atlas and Wu."""
import gzip
import json
from pathlib import Path
import re

import pandas as pd

from .atlas import OUT, PAL, RAW, WU, patient_key, require
from .fetch import verify
from .overlap import BASSEZ, QIAN, compare_libraries

TABLES = Path("data/raw/clinical")
KEY = ["batch", "donor_id"]
NAIVE = "treatment-naive"
PRIOR = "prior therapy"
UNKNOWN = "uncertain"


def read_table(name, header=0):
    return pd.read_excel(TABLES / f"{name}.xlsx", header=header, dtype=str, keep_default_na=False)


def pal_links():
    table = read_table("pal_EV4", 2)
    tumors = table[table.Condition.str.endswith("tumor")].copy()
    require(tumors["Sample Name"].is_unique and len(tumors) == 34, "Pal specimen count")
    repeats = tumors[tumors.Patient.duplicated(False)]
    require(set(repeats["Sample Name"]) ==
            {"TN-0114-T2", "ER-0114-T3", "ER-0029-7C", "ER-0029-9C"}
            and set(repeats.Patient) == {"0029", "0114"}, "Pal patient links changed")
    tumors["donor"] = "pal_Patient " + tumors.Patient
    double = tumors.Patient == "0029"
    tumors.loc[double, "donor"] = "pal_Patient " + tumors.loc[double, "Sample Name"].str.removeprefix("ER-")
    for donor, person in zip(tumors.donor, tumors.Patient):
        require(patient_key(PAL, donor) == "pal_2021::pal_Patient " + person, "Unlinked Pal patient")
    return tumors.groupby("donor")["Sample Name"].agg("|".join).to_dict()


def wang_links(links):
    """Use the 14 scRNA rows, keeping BC397 once across the GEO series."""
    table = read_table("wang_S1")
    patients = table.loc[table["scRNA-seq"] == "x", "pid"]
    aliases = {"BC17086_12": "BC17086-12", "BC1708624": "BC17086-24",
               "BC1708625": "BC17086-25", "BC1708635": "BC17086-35"}
    keys = patients.replace(aliases) + "_Tumor"
    require(len(keys) == 14 and keys.is_unique, "Wang author IDs")
    rows = links[links.batch == "wang_2024"]
    require(set(rows.donor_id) == set(keys) and len(rows) == 15 and rows.gsm.is_unique
            and set(rows.loc[rows.donor_id.duplicated(False), "donor_id"]) == {"BC397_Tumor"},
            "Wang series concordance")
    naive = set()
    for series in ("GSE248288", "GSE255107"):
        with gzip.open(RAW / f"{series}_family.soft.gz", "rt", encoding="utf8") as f:
            blocks = re.split(r"^\^SAMPLE = ", f.read(), flags=re.M)[1:]
        linked = rows[rows.series == series].set_index("gsm").donor_id.to_dict()
        require(set(linked) == {b.splitlines()[0] for b in blocks}, "Missing Wang sample")
        for block in blocks:
            flags = re.findall(r"^!Sample_characteristics_ch1 = treatment: (.+)$", block, re.M)
            require(flags == (["treatment-naïve"] if series == "GSE255107" else []),
                    "Revisit Wang treatment status")
            if flags:
                naive.add(linked[block.splitlines()[0]])
    require(set(keys) - naive == {"BC389_Tumor", "BC392_Tumor", "BC393_Tumor"},
            "Wang treatment coverage")
    return dict(zip(keys, patients)), naive


def evidence(links, wu):
    records = []

    def add(batch, donor, source_id, timing, source, m="unknown"):
        records.append((batch, donor, source_id, timing, source, m))

    for donor, names in pal_links().items():
        add(PAL, donor, names, NAIVE, "Pal EV4 + primary paper")
    table = read_table("tietscher_S1", 2)
    therapy = table["Neoadjuvant Therapy Received"]
    require(table["Patient ID"].is_unique and set(therapy) == {"yes", "no"}
            and set(table.loc[therapy == "yes", "Patient ID"]) == {"BB165", "BB171"},
            "Recheck Tietscher therapy")
    for _, row in table.loc[therapy == "no"].iterrows():
        add("tietscher_2023", "T" + row["Patient ID"], row["Patient ID"], NAIVE,
            "Tietscher Supplementary Data 1", row["M Staging"])

    table = read_table("liu_S1", 1)
    require(table["Patient ID"].is_unique and set(table["Patient ID"]) == {"1", "2", "3", "4"}
            and table["Preoperative treatments"].eq("No").all(), "Liu primary therapy")
    for i, t in enumerate((2, 3, 6, 7), 1):
        add("liu_2023", f"Patient{i}_T{t}", f"PT_{t}", NAIVE, "Liu Data S1 + GSE225600")

    wang, naive = wang_links(links)
    for donor, pid in wang.items():
        status = NAIVE if donor in naive else UNKNOWN
        source = "GSE255107" if donor in naive else "GSE248288, therapy absent"
        add("wang_2024", donor, pid, status, "Wang Table S1 + " + source)

    for n in range(1, 32):
        name = f"BIOKEY_{n}"
        add(BASSEZ, name, name, NAIVE, "BioKey cohort 1 + atlas Pre restriction")
    for n in range(41, 55):
        add(QIAN, f"qian_{n}", str(n), NAIVE, "Qian primary paper")
    for n in range(1, 4):
        add("gao_2021", f"gao_TNBC{n}", f"TNBC{n}", NAIVE, "Gao TNBC series")
    add("gao_2021", "gao_DCIS1", "DCIS1", UNKNOWN, "Gao in situ lesion")

    require(wu.sample_id.is_unique and set(wu.treatment_status) == {"Naïve", "Treated"},
            "Wu primary treatment status")
    for row in wu.itertuples():
        status = NAIVE if row.treatment_status == "Naïve" else PRIOR
        add(WU, "wu_natgen_" + row.sample_id, row.sample_id, status, "Wu Supplementary Table 1")
    return pd.DataFrame(records, columns=KEY + ["source_id", "timing", "evidence", "m_stage"])


def classify(specimens, annotation, flagged):
    frame = specimens.merge(annotation, how="outer", on=KEY, validate="1:1", indicator=True)
    require(frame._merge.eq("both").all(), "Atlas and clinical labels differ")
    frame = frame.drop(columns="_merge")
    require(all(row.patient_id == patient_key(row.batch, row.donor_id) for row in frame.itertuples()),
            "Clinical patient key drift")
    keys = set(zip(flagged.batch_a, flagged.donor_a)) | set(zip(flagged.batch_b, flagged.donor_b))
    frame["overlap_flag"] = [(a, b) in keys for a, b in zip(frame.batch, frame.donor_id)]
    frame["known_m1"] = frame.m_stage.str.startswith("M1")
    frame["conservative_discovery"] = (frame.role.eq("candidate_discovery") & frame.timing.eq(NAIVE)
                                        & ~frame.known_m1 & ~frame.batch.isin([QIAN, WU]))
    return frame


def main():
    verify(["clinical"], online=False)
    specimens = pd.read_csv(OUT / "specimens.tsv", sep="\t", keep_default_na=False)
    links = pd.read_csv(OUT / "source_links.tsv", sep="\t")
    wu = pd.read_csv("data/derived/wu/samples.tsv", sep="\t", dtype=str, keep_default_na=False)
    annotation = evidence(links, wu)
    flagged, stats = compare_libraries(specimens)
    frame = classify(specimens, annotation, flagged)
    require(set(frame.loc[frame.known_m1, "donor_id"]) == {"TBB011"}, "Review M1 exclusions")
    included = frame[frame.conservative_discovery]
    patients = included.groupby("patient_id")[["cells", "caf", "col11a1", "pi16"]].sum()
    group_counts = included.groupby("batch").patient_id.nunique().to_dict()
    require(group_counts == {BASSEZ: 31, "gao_2021": 3, "liu_2023": 4, PAL: 32,
                             "tietscher_2023": 11, "wang_2024": 11}, "Unexpected primary cohort")
    summary = dict(atlas_labels=len(frame), timing_by_label=frame.timing.value_counts().to_dict(),
                   known_m1_labels=int(frame.known_m1.sum()), overlap=stats,
                   conservative_discovery=dict(
                       patient_groups=len(patients), atlas_labels=len(included),
                       by_study=group_counts, cells=int(patients.cells.sum()), caf=int(patients.caf.sum()),
                       patients_with_caf_at_least={str(k): int((patients.caf >= k).sum())
                                                   for k in [1, 20, 50, 100]},
                       with_both_states=int(((patients.col11a1 > 0) & (patients.pi16 > 0)).sum())))
    frame.to_csv(OUT / "timing.tsv", sep="\t", index=False)
    (Path("reports") / "timing.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                                encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
