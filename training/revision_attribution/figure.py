"""Show each condition, each action and the ranking substitution for every frozen seed."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from training.revision_discovery.data import checked_save
from .protocol import REPORT,COMMANDS,read
from .results import read_csv


def main():
    rows=sorted(read_csv("conditions.csv"),key=lambda x:(int(x["gap"]),int(x["block"]),x["support"]))
    data=read_csv("menus.csv")
    summary=read(REPORT/"summary.json")
    ink="#17334B"
    dim="#51677A"
    palette=["#F5E8E1","#F9DDA9","#A0D7C8","#057568"]
    fig=plt.figure(figsize=(11.5,8.3))
    ax=fig.add_axes([.04,.07,.93,.80])
    ax.set_xlim(0,15)
    ax.set_ylim(17.3,-1.9)
    ax.axis("off")
    def text(x,y,label,size=10,color=ink,bold=False,align="center"):
        ax.text(x,y,label,fontsize=size,ha=align,va="center",color=color,
                fontweight="bold" if bold else "normal")
    def box(x,y,n):
        ax.add_patch(Rectangle((x-.48,y-.44),.96,.88,color=palette[n] if n is not None else "#E5E8EB",lw=0))
        text(x,y,str(n) if n is not None else "–",11,"white" if n==3 else ink,True)
    fig.text(.048,.948,"Does replacing the grip forecast recover a reliable seat?",fontsize=19,color=ink,weight="bold")
    fig.text(.048,.902,"Frozen v3   /   16 starts   /   3 separate resets per command   /   Each colored tile counts seats out of three",fontsize=11,color=dim)
    for x,t in [(1.5,"Matched starts"),(5.0,"Executed command"),(9.0,"Pre-pickup choice"),(13.0,"Observed grip replay")]:
        text(x,-1.48,t,12,ink,True)
    for x,t in [(.35,"Gap"),(1.25,"Draw"),(2.48,"Support"),(4,"−12"),(5,"+12"),(6,"+32")]:
        text(x,-.66,t,10,dim)
    for i in range(3):
        text(8+i,-.66,f"Seed {i}",9,dim)
        text(12+i,-.66,f"Seed {i}",9,dim)
    for i,r in enumerate(rows):
        y=i+.35
        if i%2==0:
            ax.plot([0,14.6],[y-.5]*2,color=ink if i==8 else "#CFDCE3",lw=1 if i==8 else .7)
            text(.35,y+.5,r["gap"],10,dim)
            text(1.25,y+.5,r["block"],10,ink,True)
        text(2.48,y,"Level" if r["support"]=="flat2" else "Single",10)
        for j,k in enumerate(("minus12","plus12","plus32")):
            box(j+4,y,int(r[k]))
        for s in range(3):
            items=[m for m in data if m["scene"]==r["scene"] and int(m["seed"])==s]
            box(8+s,y,sum(int(x["hit"]) for x in items))
            box(12+s,y,sum(int(x["observed_hit"]) for x in items) if all(x["observed_hit"] for x in items) else None)
    text(0,16.45,"All starts selected +32 mm." if all(set(r["choices"])=={"32"} for r in summary["seeds"])
         else "Choices vary across starts.",10,ink,True,"left")
    text(4.2,16.45,"Observed grip replay uses future sensor data for diagnosis only.",10,dim,False,"left")
    fig.text(.043,.034,"Gap and command offsets in mm. Level uses two 2 mm pads. Single uses one 3 mm end pad. Each draw appears at both gaps.",fontsize=10,color=dim)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=135)
    plt.close(fig)
    checked_save(REPORT/"placements.png",buf.getvalue())


if __name__=="__main__":
    main()
