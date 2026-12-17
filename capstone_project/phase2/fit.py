"""Rebuild both analysis populations, preserving results prior to Wang quarantine."""
import argparse
import json
import anndata as ad
import pandas as pd
from threadpoolctl import threadpool_limits

from phase2 import nmf, trajectory, bridge
from phase2.input import OUT, require

PRIMARY = OUT/"primary"


def isolate():
    PRIMARY.mkdir(exist_ok=True,parents=True)
    sizes = {}
    for name in ("cafs","myofibroblasts"):
        a = ad.read_h5ad(OUT/f"{name}.h5ad")
        keep = ~a.obs.batch.eq("wang_2024")
        b = a[keep].copy()
        require(not b.obs.patient_id.str.contains("wang_").any() and b.obs_names.is_unique,
                "Quarantined specimen or duplicated cell")
        sizes[name] = {"before":a.n_obs, "after":b.n_obs, "patients":b.obs.patient_id.nunique()}
        if name == "cafs":
            require(b.n_obs==28452 and b.obs.patient_id.nunique()==79 and b.obs.batch.nunique()==5,
                    "Check revised CAF population")
        b.write_h5ad(PRIMARY/f"{name}.h5ad",compression="lzf")
    study = pd.read_csv(OUT/"qc_by_study.tsv",sep="\t")
    study = study[study.batch.ne("wang_2024")]
    require(study.selected_caf.sum()==sizes["cafs"]["after"],"QC total mismatch")
    study.to_csv(PRIMARY/"qc_by_study.tsv",sep="\t",index=False)
    (PRIMARY/"isolation.json").write_text(json.dumps(sizes,indent=2)+"\n",encoding="utf8")
    print(sizes,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["isolate","nmf","trajectory","bridge"])
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    dest = OUT if args.initial else PRIMARY
    nmf.OUT = trajectory.WORK = bridge.OUT = dest
    with threadpool_limits(limits=1):
        {"isolate":isolate, "nmf":nmf.run, "trajectory":trajectory.run, "bridge":bridge.main}[args.step]()


if __name__ == "__main__":
    main()
