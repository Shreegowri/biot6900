"""Recreate the final quantitative figures directly from released aggregates.

Run python -m figures.final_figures from the repository root. The original
diffusion map is regenerated separately by figures.atlas_map.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("evidence/phase7")
OUT = Path("reports/figures")
NAVY, TEAL, RUST, GRID = "#132e45", "#007568", "#a34023", "#d6e0e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})


def read(table):
    return pd.read_csv(ROOT / (table + ".tsv"), sep="\t", float_precision="round_trip")


def save(fig, name):
    fig.savefig(OUT / (name+".png"), dpi=295, facecolor="white")
    plt.close(fig)


def scale(ax, ticks, label):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.7)
    ax.set_xticks(ticks)
    ax.tick_params(length=0, pad=5)
    ax.set_xlabel(label, labelpad=6)


def comparison():
    s = read("clinical/summary").set_index("model")
    keys = ["M1","M2","M3","P_control","B"]
    labs = ["Clinical categories","Receptor RNA","RNA + atlas","RNA + atlas + prolif.","RNA + immune + prolif."]
    fig, axs = plt.subplots(1,2,figsize=(7,2.36))
    fig.subplots_adjust(left=.32, right=.997, bottom=.235, top=.97, wspace=.08)
    for i,(col, lo, hi, digits, ticks, title) in enumerate([
            ("roc_auc",.710,.814,4,[.72,.74,.76,.78],"AUROC   (higher is better)"),
            ("brier",.17,.199,5,[.17,.18,.19],"Brier error   (lower is better)")]):
        ax = axs[i]
        ax.set(xlim=(lo,hi),ylim=(-.54,4.55))
        scale(ax,ticks,title)
        ax.set_yticks(range(4,-1,-1),labs if not i else [""]*5)
        for j,k in enumerate(keys):
            x = s.loc["ridge_"+k,col]
            color= TEAL if j in [2,3] else NAVY
            ax.scatter(x,4-j,s=34,color=color,zorder=4)
            ax.text(x+.036*(hi-lo),4-j,f"{x:.{digits}f}",ha="left",va="center",color=color,fontsize=8.5)
    save(fig,"response")


def tissue():
    labels = {"b":"B / plasma","tnk":"T / NK","myeloid":"Myeloid","caf":"Fibroblast",
              "epithelial":"Epithelial","endo":"Endothelial","mural":"Mural"}
    w = read("wu").set_index("panel")
    s = read("spatial").set_index("panel")
    fig, (a,b) = plt.subplots(1,2,figsize=(7,3.03))
    fig.subplots_adjust(left=.17,right=.995,top=.855,bottom=.174,wspace=.25)
    for ax in a,b:
        ax.set_ylim(-.5,6.5)
        ax.axhspan(3.5,6.5,fc="#eef4f6",zorder=-5)
    a.set_title("Matched tumors",fontsize=10,loc="left",weight="bold",color=NAVY)
    b.set_title("Regional comparisons",fontsize=10,loc="left",weight="bold",color=NAVY)
    scale(a,[0,.2,.4,.6],"Bulk vs. cell fraction (Spearman ρ)")
    scale(b,[0,.5,1],"Fraction in the expected direction")
    a.set_xlim(-.015,1.14)
    b.set_xlim(-.035,1.39)
    a.set_yticks(range(6,-1,-1),labels.values())
    b.set_yticks([])
    for i,k in enumerate(labels):
        t = w.loc["id_"+k]
        r = s.loc["id_"+k]
        a.plot([t.fraction_loo_min,t.fraction_loo_max],[6-i]*2,lw=1.9,color=TEAL)
        a.scatter(t.bulk_fraction,6-i,s=36,color=TEAL,zorder=4)
        a.text(.79,6-i,f"{t.bulk_fraction:.2f}  ({t.n})",va="center",fontsize=8.3)
        b.barh(6-i,r.positive/r.eligible,height=.49,color=TEAL if i<3 else NAVY)
        b.text(1.06,6-i,f"{r.positive}/{r.eligible}",va="center")
    save(fig,"tissue")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    comparison()
    tissue()
