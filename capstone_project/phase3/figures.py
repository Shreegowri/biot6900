"""Render reproducible donor and spatial figures from the checked Wu data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from phase2.figures import axes, save, INK, GREY, RULE, TEAL, RUST
from phase3.verify import read

BLUE="#395E96"
VIOLET="#754788"

def page(num,title,lead):
    f=plt.figure(figsize=(14,8),facecolor="white")
    f.text(.05,.94,f"BREAST CANCER   /   HELD-OUT WU STUDY                                      {num}    /    PHASE 3",
           color=TEAL,fontsize=10,weight="bold")
    f.text(.05,.866,title,color=INK,fontsize=21,weight="bold")
    f.text(.05,.816,lead,color=GREY,fontsize=12)
    return f


def residual(values,z):
    x=rankdata(values)
    r=rankdata(z)
    return x-np.polyval(np.polyfit(r,x,1),r)


def agreement():
    p=read("paired_tumors")
    t=read("paired_correlations")
    fig=page("01","Bulk RNA gives an uncertain readout of fibroblast activity",
             "Both signatures show stronger agreement in better-sampled tumors. The primary analysis includes all 19 untreated pairs.")
    ax=axes(fig,[.105,.235,.33,.475],"A    Learned score across 19 tumor pairs")
    x=residual(p.caf_nmf,p.caf_fraction)
    y=residual(p.bulk_nmf,p.caf_fraction)
    for a in [ax.axhline, ax.axvline]:
        a(0,ls="--",c="#A5B1BE",lw=.9)
    for flag,label,color in [(True,"Under 20 CAFs",RUST),(False,"20+ CAFs",TEAL)]:
        m=p.n_caf.lt(20).eq(flag)
        ax.scatter(x[m],y[m],s=79,c=color,ec="white",lw=.9,label=label,zorder=2)
    ax.set_xlabel("Within-CAF score, adjusted rank",labelpad=8)
    ax.set_ylabel("Bulk score, adjusted rank",labelpad=6)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,fontsize=10,frameon=False)
    ax=axes(fig,[.585,.235,.35,.475],"B    Agreement after adjusting for CAF abundance")
    ax.axvline(0,c=GREY,ls="--",lw=1)
    for j,(kind,color) in enumerate([("nmf",TEAL),("marker",BLUE)]):
        r=t[(t.comparison==kind)&(t.metric=="partial_bulk_caf")].sort_values("min_cafs")
        pos=np.arange(3)+(-.12 if j==0 else .12)
        ax.hlines(pos,r.lo,r.hi,color=color,lw=2)
        ax.scatter(r.estimate,pos,c=color,s=50,label=["Learned","Fixed"][j],zorder=3)
        for i,v in zip(pos,r.estimate):
            ax.text(1.01,i,f"{v:.2f}",color=color,ha="left",va="center",weight="bold",fontsize=10)
    ax.set_yticks(range(3),["All 19 pairs","20+ CAFs\n17 pairs","50+ CAFs\n15 pairs"])
    ax.set(xlim=(-.5,1),ylim=(2.5,-.5),xticks=[-.5,0,.5,1])
    ax.set_xlabel("Partial Spearman correlation and 95% interval",labelpad=8)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=2,frameon=False)
    save(fig,"wu_agreement","Each dot in A is one tumor. Ranks account for the captured CAF fraction. Intervals in B use 10,000 paired tumor resamples.")


def targets():
    cov=read("targets_coverage")
    cov=cov[cov.n_caf>=20]
    f=page("02","FAP covered more tumors. LRRC15 detections favored CAFs.",
           "Coverage required detection in at least three fibroblasts and 5% of sampled CAFs. FAP met this rule in 19 of 19 tumors and LRRC15 in 14.")
    for j,(col,title,ylab) in enumerate([("detection","A    Target detection within CAFs","CAFs with detectable target RNA (%)"),
                                          ("caf_share_detected","B    Cell identity among detections","Target-positive cells labeled as CAFs (%)")]):
        mat=cov.pivot(index="sample_id",columns="marker",values=col)[["FAP","LRRC15"]].dropna()*100
        ax=axes(f,[.107+j*.46,.215,.35,.495],title)
        ax.grid(False)
        ax.grid(axis="y",lw=.7,c=RULE)
        for row in mat.to_numpy():
            ax.plot([0,1],row,c="#ABBAC5",lw=1,zorder=1)
        for k,color in enumerate([TEAL,VIOLET]):
            v=mat.iloc[:,k]
            ax.scatter(np.full(len(v),k),v,s=46,ec="white",c=color,lw=.6,zorder=2)
            ax.hlines(v.median(),k-.09,k+.09,colors=INK,lw=2.7,zorder=3)
            ax.text(k+(.12 if k==1 else -.12),v.median(),f"{v.median():.1f}%",va="center",
                    ha="left" if k==1 else "right",color=INK,weight="bold")
        ax.set(xlim=(-.5,1.5),ylim=(-4,104),ylabel=ylab,xticks=[0,1],xticklabels=["FAP","LRRC15"])
        ax.set_xlabel(f"{len(mat)} paired tumors",labelpad=10)
    save(f,"wu_targets","Lines connect the same tumor. Black ticks show medians. Two tumors without LRRC15 detection have no defined share in B.")


def spatial():
    d=read("spatial_spots")
    contrasts=read("spatial_contrasts")
    subset=contrasts[contrasts.grid.eq("primary")&contrasts.dominant&contrasts.metric.eq("nmf_score")]
    f=page("03","Spatial localization varied across tissue sections",
           "The upper row shows pathology. The lower row maps learned score ranks within each section. Two sections lack enough local comparisons.")
    colors=["#108376","#C6663F","#CDD4DC"]
    for j,row in enumerate(subset.itertuples()):
        x=d[(d.section_id==row.section_id)&d.on_tissue_with_label].copy()
        ref=x.Classification.eq("Stroma")
        other=x.Classification.eq(row.comparison)
        for k in [0,1]:
            ax=f.add_axes([.045+j*.154,.481-k*.288,.143,.239])
            xx=x.pxl_col_in_fullres
            yy=x.pxl_row_in_fullres
            if not k:
                col=np.select([ref,other],colors[:2],default=colors[2])
                ax.set_title(row.section_id,color=INK,fontsize=11,weight="bold")
            else:
                col=plt.cm.viridis(x.nmf_score.rank(pct=True).to_numpy())
                ax.text(.5,-.11,f"Δ {row.local_delta:+.3f}" if row.estimable else "Insufficient",
                        transform=ax.transAxes,ha="center",fontsize=10,color=INK,weight="bold")
            ax.scatter(xx,yy,c=col,s=4.4 if len(x)<3000 else 2.7,lw=0)
            ax.invert_yaxis()
            ax.set_aspect("equal",adjustable="datalim")
            ax.set_axis_off()
    for i,label in enumerate(["Stroma","Main invasive label","Other labels"]):
        xx=[.055,.155,.326][i]
        f.text(xx,.118,"●",color=colors[i],fontsize=12)
        f.text(xx+.017,.118,label,fontsize=10,color=INK)
    f.text(.55,.118,"Lower rank",fontsize=9,color=GREY)
    cb=f.add_axes([.63,.118,.18,.014])
    f.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0,1),cmap="viridis"),cax=cb,orientation="horizontal",ticks=[])
    cb.set_frame_on(False)
    f.text(.822,.118,"Higher rank",fontsize=9,color=GREY)
    save(f,"wu_spatial","Δ is the median local Stroma minus invasive score difference. Only CID4535 has spots labeled exclusively as invasive cancer.")


if __name__=="__main__":
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.labelcolor":INK,"axes.labelsize":11})
    agreement()
    targets()
    spatial()
