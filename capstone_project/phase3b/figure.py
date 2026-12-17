"""Draw a study-level summary from verified specimen differences."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase3b.paths import OUT


def render():
    summary = json.loads((OUT/"spatial.json").read_text(encoding="utf8"))
    names = [("nmf_score","NMF remodeling"), ("marker_score","Fixed markers"),
             ("pan_no_lum_score","Fibroblast proxy¹"), ("epithelial_score","Epithelial control"),
             ("LRRC15","LRRC15"),("FAP","FAP")]
    ink, muted, rule = "#142f46", "#435c70", "#d9e4e7"
    fig = plt.figure(figsize=(11.5,6.45), facecolor="white")
    ax = fig.add_axes([.253,.24,.505,.50])
    def label(x,y,s,sz=11,color=ink,weight="normal",ha="left"):
        fig.text(x,y,s,fontsize=sz,color=color,weight=weight,ha=ha,va="center")
    label(.045,.94,"BREAST CANCER   /   SPATIAL VALIDATION                                          BORDET TNBC   •   PHASE 3B",10,"#126e69","bold")
    label(.045,.856,"Remodeling scores were higher in stromal regions",21,ink,"bold")
    label(.045,.798,f"{summary['eligible']} of {summary['specimens']} specimens had enough stromal and tumor-enriched spots for a comparison.",12,muted)
    ax.set_ylim(-.6,5.65)
    ax.set_xlim(-.45,.46)
    ax.axvline(0,color="#688396",lw=1.25,ls="--")
    label(.045,.725,"MEASUREMENT",9,muted,"bold")
    label(.794,.725,"MEDIAN",9,muted,"bold","center")
    label(.915,.725,"HIGHER IN STROMA",9,muted,"bold","center")
    for y,(key,name) in zip(range(5,-1,-1),names):
        record = summary["metrics"][key]
        clr = "#10746c" if y>2 else ("#ab552e" if y==2 else "#416896")
        pos = .24+.50*(y+.6)/6.25
        ax.plot([record["q1"],record["q3"]],[y,y],lw=6,color=clr,alpha=.75,solid_capstyle="round")
        ax.scatter([record["median"]],[y],s=100,facecolor=clr,edgecolor="white",lw=1.5,zorder=3)
        style = "bold" if y==5 else "normal"
        label(.045,pos,name,12,ink,style)
        label(.794,pos,f"{record['median']:+.3f}",11,ink,style,"center")
        label(.915,pos,f"{record['positive']} / {record['n']}",11,ink,style,"center")
        if y:
            ax.axhline(y-.5, color=rule,lw=.7)
    ax.set_yticks([])
    ax.set_xticks(np.arange(-.4,.41,.2))
    ax.tick_params(axis="x",colors=muted,length=0,pad=5)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Stroma minus tumor   ·   log-normalized score",fontsize=10,color=muted,labelpad=5)
    label(.045,.109,"Dots show medians. Lines span the middle 50% of specimen differences. ¹ General fibroblast markers exclude LUM.",10,muted)
    label(.045,.067,"One control lacks KRT14. Repeated patients could not be linked. Localization alone cannot establish activity per fibroblast.",10,muted)
    label(.045,.025,"Wang et al. 2024   /   Zenodo 14204217    •    Direct pathology annotations on one section per specimen",9,muted)
    path = Path("reports/figures/phase3b_spatial.png")
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(path,dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    render()
