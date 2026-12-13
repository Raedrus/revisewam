"""Paired controls, achieved depth match and held-out retrieval by representation."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from training.revision_discovery.data import checked_save
from .audit import rows
from .protocol import REPORT


def main():
    ink="#15334B"
    teal="#007D75"
    gray="#506477"
    amber="#C85B2C"
    blue="#4869B3"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":10,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray,"axes.edgecolor":"#C9D5DB"})
    fig,axs=plt.subplots(1,3,figsize=(13.3,5.0),gridspec_kw={"width_ratios":[1,1,1.15]})
    fig.subplots_adjust(left=.05,right=.98,bottom=.22,top=.72,wspace=.46)
    fig.text(.03,.92,"Can we isolate a change in how the tab is held?",fontsize=18,weight="bold")
    fig.text(.03,.852,"Phase 2C   /   Four reset blocks at each stop gap   /   Three repeats per condition   /   Frozen +12 mm pickup",color=gray,fontsize=11)
    for ax,name in zip(axs,["A    Color-only pitch shift","B    Single pad  −  2 mm level","C    Correct condition matches"]):
        ax.set_title(name,loc="left",pad=16,fontsize=11,weight="bold",color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E7EBEE",lw=.8)
        ax.tick_params(length=0,pad=5)
    x=np.arange(8)
    labels=[f"{g}  ·  {b}" for g in (4,16) for b in range(1,5)]
    for ax in axs[:2]:
        ax.set_yticks(x,labels)
        ax.set_ylim(7.55,-.55)
        ax.axhline(3.5,color="#BDCDD4",lw=.9)
        ax.axvline(0,color=gray,lw=.8)
    ax=axs[0]
    def order(r):
        return int(r["gap"]),int(r["block"])
    ctl=sorted(rows("color.csv"),key=order)
    ax.axvspan(-.6,.6,color="#E1F4EC",zorder=-1)
    for k,off,symbol,color,label in [("own",-.18,"o",amber,"Own images"),("shared_green",.02,"s",teal,"Same green"),("shared_blue",.20,"^",blue,"Same blue")]:
        ax.scatter([float(r[k]) for r in ctl],x+off,s=26,c=color,marker=symbol,label=label,zorder=3)
    ax.set_xlabel("Blue − green at arrival (°)",labelpad=10)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.4),frameon=False,ncol=3,fontsize=8,handletextpad=.15,columnspacing=.5)
    ax=axs[1]
    pairs=sorted([r for r in rows("contrasts.csv") if r["level"]=="flat2"],key=order)
    ax.axvspan(-.5,.5,color="#E1F4EC",zorder=-1)
    ax.scatter([float(r["depth_mm"]) for r in pairs],x,s=32,c=teal,zorder=3)
    for j,r in enumerate(pairs):
        ax.text(1.04,j,f'{float(r["pitch_deg"]):+.2f}°',transform=ax.get_yaxis_transform(),
                fontsize=9,va="center",color=ink)
    ax.set_xlabel("Depth shift (mm)    /    Pitch at right",labelpad=10)
    ax=axs[2]
    classes=rows("condition.csv")
    names=["rgb","start","pred0","pred1","pred2","code0","code1","code2"]
    ax.set_yticks(x,["RGB","DINOv2","Forecast 0","Forecast 1","Forecast 2","Reader 0","Reader 1","Reader 2"])
    ax.set_ylim(7.6,-.6)
    ax.set_xlim(-.25,8.25)
    ax.set_xticks([0,2,4,6,8])
    ax.axvline(4,color=gray,lw=.8,ls="--")
    for g,col,off in [("4",teal,-.18),("16",blue,.18)]:
        d={r["view"]:float(r["correct"]) for r in classes if r["gap"]==g}
        ax.barh(x+off,[d[k] for k in names],height=.31,color=col,label=g+" mm")
    ax.set_xlabel("Other-block matches out of 8",labelpad=10)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.4),frameon=False,ncol=2,fontsize=9)
    fig.text(.03,.016,"Rows in A and B show gap (mm) · block. Shading marks the allowed range. Panel C scores fixed support labels, independent of the physical gate.",color=gray,fontsize=9)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=140)
    plt.close(fig)
    checked_save(REPORT/"isolation.png",buf.getvalue())


if __name__=="__main__":
    main()
