"""Render the two discovery figures from the rebuilt primary tables."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path("work/phase2/primary")
OUT=Path("reports/figures")
INK="#142D40"
GREY="#536A78"
RULE="#DCE5E8"
TEAL="#007D74"
RUST="#BD4F29"
STUDIES={"bassez_2021":"#3468A0","gao_2021":"#D28E27","liu_2023":"#AD4E79",
         "pal_2021":"#088774","tietscher_2023":"#73599B"}


def table(key):
    return pd.read_csv(ROOT/f"{key}.tsv",sep="\t")


def report(key):
    return json.loads((ROOT/f"{key}.json").read_text(encoding="utf8"))


def page(number,title,subtitle):
    fig=plt.figure(figsize=(14,8),facecolor="white")
    fig.text(.055,.94, f"BREAST CANCER    /    FIBROBLAST DISCOVERY                                      {number}    /    PHASE 2",
             fontsize=10,weight="bold",color=TEAL)
    fig.text(.055,.868,title,fontsize=22,color=INK,weight="bold")
    fig.text(.055,.816,subtitle,color=GREY,fontsize=12)
    return fig


def axes(fig, box, title):
    ax=fig.add_axes(box)
    ax.set_title(title,loc="left",fontweight="bold",color=INK,pad=12,fontsize=13)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=GREY,length=0,pad=5)
    ax.grid(axis="x",linewidth=.7,color=RULE)
    ax.set_axisbelow(True)
    return ax


def key(fig,x,y):
    handles=[Line2D([],[],color=color,marker="o",ls="none",markersize=7,
                    label=study.split("_")[0].capitalize()) for study,color in STUDIES.items()]
    fig.legend(handles=handles,bbox_to_anchor=(x,y),loc="center",ncol=5,columnspacing=1,
               handletextpad=.2,fontsize=9,frameon=False,labelcolor=GREY)


def save(fig,name,note):
    fig.add_artist(Line2D([.055,.95],[.087,.087],color=RULE,lw=1))
    fig.text(.055,.044,note,fontsize=10,color=GREY)
    fig.savefig(OUT/f"{name}.png",dpi=155,facecolor="white")
    plt.close(fig)


def factor():
    a=report("nmf")
    p=table("nmf_patients").query("eligible_for_fit")
    w=table("nmf_weights")
    s=table("nmf_stability").query("kind == 'study'")
    fig=page("01","A matrix-remodeling program recurs across five studies",
             f"{a['eligible_patients']} patient groups contributed {a['primary']['n_cells']:,} sampled fibroblasts. "
             f"Refitting without each study recovered {s.shared.min()}–{s.shared.max()} of the 20 genes.")
    ax=axes(fig,[.137,.187,.288,.535],"A    Genes in the learned score")
    ax.barh(w.symbol,100*w.weight,color=[TEAL if v!="other" else "#8096AA" for v in w.anchor_group],
            height=.69)
    ax.invert_yaxis()
    ax.margins(y=.012)
    ax.tick_params(axis="y",labelsize=9.5)
    ax.set_xlabel("Share of score weight (%)",labelpad=8)
    ax.set_xlim(0,8.7)
    ax.set_xticks(range(0,9,2))
    ax=axes(fig,[.55,.225,.38,.497],"B    Scores after withholding each study")
    lo,hi=p[["nmf_score","study_out_score"]].values.min()-.15,p[["nmf_score","study_out_score"]].values.max()+.18
    ax.plot([lo,hi],[lo,hi],"--",lw=1.3,c="#9CAEB8")
    for study,color in STUDIES.items():
        sub=p[p.batch==study]
        ax.scatter(sub.nmf_score,sub.study_out_score,s=50,c=color,edgecolors="white",lw=.7,alpha=.9)
    ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="Score from all five studies",ylabel="Score with the patient's study omitted")
    ax.text(.04,.92,f"Spearman ρ = {a['study_out_spearman_eligible']:.3f}",transform=ax.transAxes,fontsize=12,weight="bold",color=INK)
    key(fig,.74,.134)
    save(fig,"program","Teal bars identify prespecified anchor genes. Each point represents one patient. The dashed line shows equal scores. These are discovery checks.")


def ordering():
    t=report("trajectory")["primary"]
    c=table("trajectory_cells").query("connected")
    d=table("trajectory_patients").query("eligible")
    s=table("trajectory_stability").set_index("comparison")
    fig=page("02","The graph does not support a single direction of change",
             f"Marker balance rose in {t['positive']} of {t['eligible']} patient groups. "
             f"Rank agreement after reversing the POSTN-rooted order was only {s.loc['reverse','median_rho']:.3f}.")
    ax=axes(fig,[.097,.23,.352,.49],"A    Diffusion coordinates by source study")
    mix=c.sample(frac=1,random_state=31)
    ax.scatter(mix.DC1,mix.DC2,c=mix.batch.map(STUDIES),alpha=.57,s=6,linewidth=0)
    ax.set_xlabel("Diffusion component 1",labelpad=6)
    ax.set_ylabel("Diffusion component 2",labelpad=6)
    key(fig,.268,.138)
    ax=axes(fig,[.586,.227,.354,.493],"B    Changes within individual patients")
    for i,(study,color) in enumerate(STUDIES.items()):
        group=d[d.batch==study].sort_values("patient_id")
        x=group.delta_balance.to_numpy()
        jitter=np.random.default_rng(40+i).uniform(-.22,.22,size=len(x))
        ax.scatter(x,i+jitter,s=40,color=color,edgecolors="white",lw=.6)
        ax.plot([np.median(x)]*2,[i-.31,i+.31],color=INK,lw=2.5)
    ax.axvline(0,color=RUST,lw=1.2,ls="--")
    ax.set_yticks(range(5),[f"{k.split('_')[0].capitalize()} ({(d.batch==k).sum()})" for k in STUDIES])
    ax.set_ylim(4.62,-.62)
    ax.set_xlabel("Late minus early marker balance (log scale)",labelpad=7)
    ax.text(.5,-.207,"Dark ticks mark study medians. Dashed line marks zero.",ha="center",
            color=GREY,transform=ax.transAxes,fontsize=9.5)
    save(fig,"trajectory",f"Among {t['sampled']:,} cells, {100*t['same_study']:.1f}% of links stayed within study versus {100*t['expected_same_study']:.1f}% under random mixing. "
         "Graph position does not establish elapsed time or lineage.")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.labelcolor":INK,"axes.labelsize":11,
                         "xtick.labelsize":10,"ytick.labelsize":10})
    factor()
    ordering()
