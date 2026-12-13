"""One paired visual readback from measured terminal receipts."""
import csv,io
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from training.revision_discovery.data import checked_save
from .protocol import OUT,REPORT,COMMANDS,read,require


def main():
    summary=read(REPORT/"summary.json")
    with (REPORT/"groups.csv").open() as f:
        groups={(int(r["condition"]),r["mode"],int(r["command"])):int(r["seats"]) for r in csv.DictReader(f)}
    with (REPORT/"conditions.csv").open() as f:
        cases={(int(r["condition"]),r["mode"]):r for r in csv.DictReader(f)}
    picks=[]
    issued=read(OUT/"decisions.json")["scenes"]
    for j in read(OUT/"manifest.json")["scenes"]:
        v=set(issued[j["scene_id"]]["choices"].values())
        require(len(v)==1,"Display seed differences separately")
        picks.append(v.pop())
    ink="#102e42"
    gray="#4a6476"
    teal="#08796f"
    colors=["#e8eef2","#ffe3aa","#f5b755",teal]
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink})
    fig=plt.figure(figsize=(11,8.2),facecolor="white")
    fig.text(.047,.94,"Did the same grasp keep working?",fontsize=21,weight="bold")
    fig.text(.048,.897,"Each cell counts seats in three attempts. A dark outline marks the choice made by all frozen v3 seeds.",
             fontsize=11,color=gray)
    ax=fig.add_axes([.04,.128,.93,.736])
    ax.set_xlim(-.1,11.5)
    ax.set_ylim(-1.6,14.55)
    ax.axis("off")
    for x,name in ((.05,"Condition"),(2.08,"Draw"),(3.02,"v3")):
        ax.text(x,12.78,name,weight="bold",color=gray,va="center",fontsize=10)
    for mode,x,title in (("recaptured",4.1,"Recaptured RGB"),("shared",7.99,"Shared RGB")):
        ax.text(x+1.5,13.95,title,fontsize=14,ha="center",weight="bold")
        for k,c in enumerate(COMMANDS):
            ax.text(x+k+.5,12.8,f"{c:+d} mm".replace("-","−"),fontsize=10,ha="center",va="center",color=gray)
        for i in range(1,13):
            y=12.85-i-.29*((i>6)+(i>8)+(i>10))
            r=cases[i,mode]
            if mode=="recaptured":
                desc=dict(IO="Right · close",tight="Left · tight",open="Left · open")[r["layout"]]
                ax.text(.05,y,f"{i:02d}   {desc}",fontsize=10.5,va="center")
                ax.text(2.32,y,r["block"],ha="center",va="center",color=gray)
                ax.text(3.16,y,f"{picks[i-1]:+d}",weight="bold",ha="center",va="center")
                if i in (7,9,11):
                    ax.plot([.05,11],[y+.65]*2,color="#aebdc5",lw=.8)
            for k,c in enumerate(COMMANDS):
                n=groups[i,mode,c]
                picked=picks[i-1]==c
                ax.add_patch(FancyBboxPatch((x+k+.062,y-.398),.875,.796,
                    boxstyle="round,pad=0.007,rounding_size=0.065",facecolor=colors[n],
                    edgecolor=ink if picked else "none",linewidth=2))
                ax.text(x+k+.5,y,str(n),color="white" if n==3 else ink,
                         fontsize=12,va="center",ha="center",weight="bold")
        s=summary[mode]
        ax.text(x+1.5,-1.21,f"{s['variable_groups']}/36 variable   ·   v3 seated {s['v3'][0]['seats']}/36",
                ha="center",fontsize=10.5,weight="bold")
    fig.text(.05,.058,"Amber marks commands that both seated and missed. Paired left layouts share one draw. Each arm ran 108 attempts.",
            fontsize=10,color=gray)
    buf=io.BytesIO()
    fig.savefig(buf,dpi=145)
    plt.close(fig)
    checked_save(REPORT/"repeatability.png",buf.getvalue())


if __name__=="__main__":
    main()
