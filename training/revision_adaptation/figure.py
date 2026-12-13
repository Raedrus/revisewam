"""Paired effects by regime and draw, shared physical menus for all three seeds."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from .protocol import REPORT,REGIMES,read,require
from .results import rows
from training.revision_discovery.data import checked_save

NAVY="#122C43"
GREY="#506578"
TEAL="#087269"
RUST="#AA4024"


def main():
    result=read(REPORT/"summary.json")
    require(read(REPORT/"independent.json")["exact"],"Independent audit required")
    allrows={(r["arm"],int(r["seed"]),r["regime"]):int(r["hits"]) for r in rows("totals.csv")}
    draws=rows("draws.csv")
    fig=plt.figure(figsize=(12,7),facecolor="white")
    fig.text(.054,.925,"Did pickup practice improve the first choice?",size=21,weight="bold",color=NAVY)
    fig.text(.054,.866,"Phase 3B    /    8 unseen draws    /    144 paired menus per seed    /    432 shared simulator attempts",
             size=12,color=GREY)
    methods=[("v3","Frozen v3"),("primary","DINOv2 + replay"),("matched_knn","Matched retrieval"),
             ("archive_knn","Archive retrieval"),("reuse_forecast","Reuse forecast"),
             ("bias","Constant correction"),("coord","CoordConv + replay"),
             ("archive_only","Archive DINOv2"),("no_replay","Practice DINOv2"),
             ("fixed_-12","Always −12"),("fixed_12","Always +12"),("fixed_32","Always +32")]
    ax=fig.add_axes([.052,.175,.425,.59])
    ax.set(xlim=(0,6.4),ylim=(12.1,-.55))
    ax.axis("off")
    fig.text(.054,.793,"First-choice seats out of 144",weight="bold",size=13,color=NAVY)
    for i in range(3):
        ax.text(3.6+1.07*i,0,"Seed "+str(i),ha="center",va="center",size=10,color=GREY)
    for y,(key,title) in enumerate(methods,1):
        mid=y*.954
        bg=("#D9F1ED" if key=="primary" else "#E4EDF5" if key=="v3" else "#F4F6F8" if y%2 else "white")
        ax.add_patch(FancyBboxPatch((.01,mid-.438),6.35,.876,boxstyle="round,pad=0.005,rounding_size=.055",
                     facecolor=bg,edgecolor="none"))
        wt="bold" if y<=2 else "normal"
        ax.text(.12,mid,title,color=NAVY,size=10.5,va="center",weight=wt)
        for s in range(3):
            ax.text(3.6+1.07*s,mid,str(allrows[key,s,"all"]),ha="center",va="center",weight=wt,size=11,color=NAVY)
    def grid(rect,values,names,maximum):
        z=fig.add_axes(rect)
        z.set(xlim=(-.5,2.5),ylim=(len(names)-.5,-.5))
        z.axis("off")
        for i in range(3):
            z.text(i,-1,"Seed "+str(i),ha="center",va="center",size=10,color=GREY)
        for i,line in enumerate(values):
            z.text(-.61,i,names[i],ha="right",va="center",size=10.5,color=NAVY)
            for k,v in enumerate(line):
                color=TEAL if v>0 else RUST if v<0 else GREY
                alpha=.09 if not v else .25+.75*min(1,abs(v)/maximum)
                z.add_patch(FancyBboxPatch((k-.48,i-.45),.96,.90,
                     boxstyle="round,pad=0.005,rounding_size=.05",facecolor=color,alpha=alpha,edgecolor="none"))
                z.text(k,i,f"{v:+d}" if v else "0",color="white" if alpha>.64 else NAVY,va="center",
                       ha="center",weight="bold",size=11)
    fig.text(.536,.793,"DINOv2 + replay minus frozen v3",weight="bold",size=13,color=NAVY)
    values=[[allrows["primary",s,r]-allrows["v3",s,r] for s in range(3)] for r in (*REGIMES,"all")]
    grid([.661,.407,.284,.31],values,["IO free","OI free","IO close","IO 16 mm","OI 16 mm","IO 4 mm","Total"],max(4,np.max(np.abs(values[:6]))))
    fig.text(.536,.347,"Net seats by draw",weight="bold",size=12,color=NAVY)
    for d in range(1,9):
        x=.606+(d-1)*.046
        fig.text(x,.303,str(d),size=9,color=GREY,ha="center")
        for s in range(3):
            v=int(next(r["net"] for r in draws if int(r["draw"])==d and int(r["seed"])==s))
            y=.265-s*.039
            if d==1:
                fig.text(.536,y,"Seed "+str(s),size=9.5,color=GREY)
            fig.text(x,y,f"{v:+d}" if v else "0",ha="center",weight="bold",size=10.5,
                     color=TEAL if v>0 else RUST if v<0 else GREY)
    fig.text(.054,.099,"Each regime has 24 menus. A draw contains six starts, each repeated three times. Seeds share outcomes.",
             color=GREY,size=10.5)
    fig.text(.054,.052,f"At least one command seated on {result['seeds'][0]['possible']} of 144 menus. All menus count toward the first-choice totals.",
             color=GREY,size=10.5)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=145)
    plt.close(fig)
    checked_save(REPORT/"panel.png",buf.getvalue())


if __name__=="__main__":
    main()
