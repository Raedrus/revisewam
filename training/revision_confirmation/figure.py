"""Render descriptive summaries from the sealed comparison, without reselecting conditions."""
import csv
from io import BytesIO
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from training.revision_discovery.data import checked_save
from .protocol import REPORT, CANDIDATE, REGIMES, read, require

INK="#172E41"
TEAL="#037D74"
AMBER="#BA5929"
GRAY="#5C7284"
LIGHT="#DFE6EB"
BLUE="#405AB0"


def rows(name):
    with (REPORT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    v=read(REPORT/"summary.json")
    require(read(REPORT/"independent.json")["exact"],"Audit required")
    delta=v["paired"]
    totals={(int(x["seed"]), x["regime"], x["arm"]):x for x in rows("totals")}
    def count(k,r="all",key="hits"):
        return np.asarray([int(totals[s,r,k][key]) for s in range(3)])
    def label(k):
        return f"{100*count(k).mean()/648:.1f}%"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
        "xtick.color":GRAY,"ytick.color":INK,"axes.labelcolor":GRAY,"axes.spines.top":False,
        "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
        "axes.axisbelow":True})
    fig=plt.figure(figsize=(13.5,9.5),facecolor="white")
    def txt(x,y,s,sz=11,color=INK,bold=False,**kw):
        fig.text(x,y,s,size=sz,color=color,weight="bold" if bold else "normal",**kw)
    txt(.055,.951,"REVISEWAM    /    PROSPECTIVE SIMULATION STUDY",11,TEAL,True)
    txt(.945,.951,"36 draws    ·    648 menus    ·    1,944 attempts",11,GRAY,ha="right")
    txt(.055,.892,"First-choice seating with selective grip forecasts",24,INK,True)
    txt(.055,.846,"Frozen v3",12,GRAY,True)
    txt(.055,.796,label("v3"),24,INK,True)
    txt(.24,.846,"Gated retrieval",12,TEAL,True)
    txt(.24,.796,label(CANDIDATE),24,TEAL,True)
    txt(.465,.846,"Paired difference",12,GRAY,True)
    txt(.465,.796,f"{100*delta['mean']:+.1f} pp",24,INK,True)
    txt(.718,.846,"95% draw-level interval",12,GRAY,True)
    txt(.718,.796,f"{100*delta['lower']:+.1f} to {100*delta['upper']:+.1f} pp",21,INK,True)
    txt(.055,.727,"A    Seats by condition",15,INK,True)
    txt(.945,.727,"Mean across three frozen model seeds   /   108 menus per row",10,GRAY,ha="right")
    reg=["IO free","OI free","IO close · 0.8 mm","IO level · 16 mm","OI level · 16 mm","IO level · 4 mm"]
    left=.218
    ax=fig.add_axes([left,.401,.52,.264])
    series=[("v3","Frozen v3",GRAY,"o"),(CANDIDATE,"Gated",TEAL,"D"),("matched_knn","Always",BLUE,"s")]
    yy=np.arange(6)
    ax.set(yticks=yy,yticklabels=reg,xticks=[0,18,36,54,72,90,108],xlim=(-2,110),ylim=(5.6,-.6))
    ax.grid(axis="x",color=LIGHT,lw=.8)
    ax.tick_params(length=0,pad=8)
    for x in [.5,1.5,2.5,3.5,4.5]:
        ax.axhline(x,color=LIGHT,lw=.65)
    for i,(k,s,color,marker) in enumerate(series):
        y=yy+(i-1)*.218
        values=np.array([count(k,r).mean() for r in REGIMES])
        ax.hlines(y,0,values,color=color,lw=1.55,alpha=.67)
        ax.scatter(values,y,color=color,s=29,marker=marker,clip_on=False,zorder=4)
        col=[.78,.85,.92][i]
        txt(col,.677,s,10,color,True,ha="center")
        for g,a in enumerate(values):
            txt(col,.401+.264*(5.6-g)/6.2,f"{a:.1f}",11,color,i==1,ha="center",va="center")
    txt(.055,.320,"B    Change in seats per draw",15,INK,True)
    txt(.945,.320,"Gated retrieval minus v3   /   18 menus per draw",10,GRAY,ha="right")
    ax=fig.add_axes([.093,.122,.84,.16])
    xs=np.arange(1,37)
    diffs=np.array([x["draw_net"] for x in v["seeds"]])
    h=diffs.mean(axis=0)
    require(np.allclose(h/18,delta["draws"]),"Plot drift")
    ax.bar(xs,h,color=[TEAL if d>0 else AMBER for d in h],width=.69)
    ax.vlines(xs,diffs.min(0),diffs.max(0),color=INK,lw=1.35)
    ax.scatter(xs[h==0],h[h==0],color=GRAY,s=15,zorder=5)
    ax.axhline(0,color=INK,lw=.9)
    ax.yaxis.set_major_locator(MaxNLocator(6,integer=True))
    ax.set(xlim=(.3,36.7),ylim=(min(-.6,diffs.min()-.55),max(1.,diffs.max()+.65)),
           xticks=[1,3,6,9,12,15,18,21,24,27,30,33,36])
    ax.grid(axis="y",color=LIGHT,lw=.8)
    ax.tick_params(length=0,pad=6)
    txt(.055,.054,"Bars show seed means. Thin lines span seeds. Gray dots mark zero. Each draw includes all six conditions and all failed menus.",10,GRAY)
    txt(.055,.027,"The interval uses 36 paired draws. Seeds and repeats share starts.  pp = percentage points.",10,GRAY)
    out=BytesIO()
    fig.savefig(out,format="png",dpi=175,facecolor="white")
    plt.close(fig)
    checked_save(REPORT/"comparison.png",out.getvalue())


if __name__=="__main__":
    main()
