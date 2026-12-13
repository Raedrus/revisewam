"""Display the sealed support decisions and physical evidence on separate scales."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from training.revision_discovery.data import checked_save
from .protocol import REPORT,REGIMES,read,require
from .results import rows

DARK="#16344A"
MUTED="#516A7A"
GREEN="#007365"
BLUE="#426B93"
RUST="#B1422D"


def main():
    proof=read(REPORT/"verification.json")
    require(proof["exact"] and read(REPORT/"independent.json")["exact"],"Incomplete verification")
    data=rows("support")
    radius=proof["radius"]
    values={(r["arm"],int(r["seed"]),r["regime"]):int(r["hits"]) for r in rows("totals")}
    labels=["IO free","OI free","IO close","IO 16 mm","OI 16 mm","IO 4 mm","IO 10 mm*"]
    fig=plt.figure(figsize=(12,7),facecolor="white")
    fig.text(.052,.918,"When did the robot change its forecast?",size=22,weight="bold",color=DARK)
    fig.text(.052,.858,"Phase 3C    /    8 fresh draws    /    144 matched menus    /    24 additional challenge menus",
             size=12,color=MUTED)
    fig.text(.052,.779,"Distance to practiced starts",size=14,color=DARK,weight="bold")
    fig.text(.565,.779,"First-choice seats",size=14,color=DARK,weight="bold")
    ax=fig.add_axes([.143,.29,.345,.407])
    maxd=max(float(x["dnew"]) for x in data)*1.05
    ax.axvspan(0,radius,color="#E1F1ED")
    ax.axvline(radius,lw=1.3,ls="--",color=GREEN)
    ax.text(radius,.99," limit",transform=ax.get_xaxis_transform(),ha="left",va="top",size=9,color=GREEN)
    for i,r in enumerate(REGIMES):
        points=sorted([x for x in data if x["regime"]==r],key=lambda v:v["draw"])
        for k,p in enumerate(points):
            ax.scatter(float(p["dnew"]),i+(k-3.5)*.055,s=39,edgecolors="white",linewidth=.55,
                       color=GREEN if p["accepted"]=="True" else BLUE,zorder=3)
    ax.set(xlim=(0,maxd),ylim=(6.62,-.75),yticks=range(7),yticklabels=labels)
    ax.tick_params(axis="both",length=0,labelsize=10,pad=7,colors=DARK)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y",color="#D8E3E9",lw=.75)
    ax.set_xlabel("Squared distance to nearest practice key",fontsize=10,labelpad=8,color=MUTED)
    ax.axhline(5.52,color="#B7CBD4",lw=1)
    fig.text(.143,.725,"●  Within support",color=GREEN,size=10)
    fig.text(.295,.725,"●  Fall back to v3",color=BLUE,size=10)
    chart=fig.add_axes([.56,.22,.395,.545])
    chart.axis("off")
    chart.set(xlim=(0,7.6),ylim=(9.4,-.42))
    for s in range(3):
        chart.text(4.25+1.28*s,.04,f"Seed {s}",ha="center",size=10,color=MUTED)
    lines=[("v3","Frozen v3"),("matched_knn","Always retrieve"),("primary","Always use G update"),
           ("support_retrieval","Gated retrieval"),("support_G","Gated G update"),
           ("selector","Full selector"),("observed","Measured hand†")]
    for i,(arm,title) in enumerate(lines):
        y=i+.85
        if i==5:
            chart.axhspan(y-.44,y+.44,color="#DBF0EC")
        weight="bold" if i in (0,5) else "normal"
        chart.text(.1,y,title,va="center",size=10.5,color=DARK,weight=weight)
        for s in range(3):
            chart.text(4.25+1.28*s,y,str(values[arm,s,"matched"]),ha="center",va="center",color=DARK,
                       weight=weight,size=11.5)
    chart.axhline(7.43,color="#B7CBD4",lw=1)
    for i,(name,title) in enumerate((("matched","Net vs v3  / 144"),("IO_10","Net at 10 mm*  / 24"))):
        y=8.03+i*.9
        chart.text(.1,y,title,va="center",color=DARK,size=10.5,weight="bold")
        for s in range(3):
            n=values["selector",s,name]-values["v3",s,name]
            chart.text(4.25+1.28*s,y,f"{n:+d}" if n else "0",ha="center",va="center",weight="bold",
                       size=12,color=GREEN if n>0 else RUST if n<0 else DARK)
    fig.text(.052,.127,"The support check also requires a closer practice key than any archive key. Each dot represents one start.",
             color=MUTED,size=10)
    fig.text(.052,.077,"* The 10 mm challenge is scored separately.     † Measured hands are available only after pickup.",
             color=MUTED,size=10)
    f=io.BytesIO()
    fig.savefig(f,format="png",dpi=140)
    plt.close(fig)
    checked_save(REPORT/"selection.png",f.getvalue())


if __name__=="__main__":
    main()
