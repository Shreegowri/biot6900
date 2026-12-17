"""Make a deidentified, binned map of the primary diffusion graph.

Run with --rebuild after Phase 2 to verify the aggregated release. Without
--rebuild, draw the two maps from the supplied counts alone.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# This script writes a PNG and never needs a desktop or a local Tcl/Tk install.
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from phase6.atlas import locked

ROOT = Path("figures")
KEYS = ["CA12+", "COL11A1+", "DPT+", "LAMP5", "PI16+"]
STUDIES = ["bassez_2021","gao_2021","liu_2023","pal_2021","tietscher_2023"]
SCALE = 2.5


def aggregate():
    x = locked("trajectory_cells.tsv")
    assert len(x)==7498 and x.connected.all() and x.atlas_id.is_unique
    assert x.patient_id.nunique()==79 and np.isfinite(x[["DC1","DC2"]]).all().all()
    x["label"] = x.author_cell_type.str.extract(r"^CAFs \(([^)]+)\)$")
    assert set(x.label)==set(KEYS) and set(x.batch)==set(STUDIES)
    # These are independent marginal counts, never donor-level labels.
    xy = [np.floor(x[c]/SCALE).astype(int) for c in ["DC1","DC2"]]
    return pd.concat([pd.crosstab(xy,x[col]) for col in ("label","batch")],
                     axis=1)[KEYS+STUDIES].reset_index()


def render():
    t = pd.read_csv(ROOT/"atlas_grid.tsv",sep="\t")
    counts=t[KEYS].sum(axis=1)
    assert counts.sum()==7498 and counts.equals(t[STUDIES].sum(axis=1))
    assert not t.duplicated(["DC1","DC2"]).any()
    f, axes = plt.subplots(1,2,figsize=(6.45,3.35),sharey=True)
    f.subplots_adjust(left=.089,right=.984,bottom=.28,top=.875,wspace=.19)
    for ax,keys,colors,title in zip(axes,[KEYS,STUDIES],
        [["#9F3A26","#086054","#2A70A6","#AF8016","#754C92"],
         ["#235AA6","#B84D75","#35906D","#9F5816","#7459AB"]],
        ["Published fibroblast label","Study of origin"]):
        sums = t[keys].max(axis=1)
        winner = t[keys].idxmax(axis=1)
        winner[t[keys].eq(sums,axis=0).sum(axis=1)>1]="Tie"
        handles=[]
        for k,c in zip(keys+["Tie"],colors+["#A3ACB0"]):
            keep=winner==k
            ax.bar(t.DC1[keep]*SCALE, SCALE, width=SCALE, bottom=t.DC2[keep]*SCALE,
                   align="edge", color=c, lw=0)
            label=k.split("_")[0].capitalize() if "_" in k else k
            handles.append(Line2D([0],[0],lw=0,marker="s",markersize=6,color=c,label=label))
        ax.set_title(title,color="#142D46",weight="bold",fontsize=10,pad=6)
        ax.set(xlim=(-42,99),ylim=(-65,95),xticks=[-25,0,25,50,75],yticks=[-50,-25,0,25,50,75])
        ax.spines[["right","top"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#aab5bd")
        ax.tick_params(length=2,labelsize=8,colors="#526276")
        ax.set_xlabel("Diffusion component 1",fontsize=8.5,labelpad=1)
        ax.legend(handles=handles,ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.5,-.21),
                  fontsize=7.8,columnspacing=.78,handletextpad=.28,handlelength=.8)
    axes[0].set_ylabel("Diffusion component 2",fontsize=8.5)
    Path("reports/figures").mkdir(exist_ok=True, parents=True)
    f.savefig(Path("reports/figures/atlas.png"),dpi=320)
    plt.close(f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild",action="store_true")
    if p.parse_args().rebuild:
        pd.testing.assert_frame_equal(aggregate(),pd.read_csv(ROOT/"atlas_grid.tsv",sep="\t"))
    render()
