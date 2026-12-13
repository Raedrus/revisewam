"""All eight paired draws and the fixed action comparison on the same menus."""
import io
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from training.revision_discovery.data import checked_save
from .protocol import REPORT,read
from .results import read_csv


def main():
    conditions={(int(r["block"]),int(r["gap"])):r for r in read_csv("conditions.csv")}
    menus=read_csv("menus.csv")
    totals=read(REPORT/"summary.json")
    ink="#17334B"
    dim="#4C6275"
    teal="#087669"
    blue="#395FAC"
    palette=["#EBEEF1","#FADEAE","#95D7C4",teal]
    fig=plt.figure(figsize=(12.4,6.3))
    fig.text(.045,.92,"Can the grip forecast change a repeatable placement decision?",
             fontsize=18,weight="bold",color=ink)
    fig.text(.045,.86,"Eight fresh paired draws    /    Level supports    /    Three executions per command and gap    /    Frozen v3",
             fontsize=11,color=dim)
    ax=fig.add_axes([.04,.15,.56,.64])
    ax.set_xlim(-1.15,10.15)
    ax.set_ylim(8.1,-2.45)
    ax.axis("off")
    def text(x,y,label,sz=10,c=ink,bold=False):
        ax.text(x,y,label,fontsize=sz,color=c,ha="center",va="center",fontweight="bold" if bold else "normal")
    text(-.58,-.77,"Draw",9,dim)
    for b in range(1,9):
        text(-.58,b-.7,str(b),10,ink,True)
    for g,start in [(4,.45),(16,5.55)]:
        text(start+1.75,-1.93,f"{g} mm gap",13,ink,True)
        for i,lab in enumerate(("−12","+12","+32","Pick","Replay")):
            text(start+i*.94,-.77,lab,9,dim)
        for b in range(1,9):
            row=conditions[b,g]
            by_seed=[[m for m in menus if m["scene"]==row["scene"] and int(m["seed"])==s] for s in range(3)]
            def tile(i,values):
                x=start+.94*i
                y=b-.7
                if None in values:
                    text(x,y,"–")
                    return
                n=min(values)
                label=str(n) if max(values)==n else f"{n}–{max(values)}"
                ax.add_patch(Rectangle((x-.42,y-.42),.84,.84,color=palette[n],lw=0))
                text(x,y,label,10,"white" if n==3 else ink,True)
            for i,k in enumerate(("minus12","plus12","plus32")):
                tile(i,[int(row[k])])
            for i,k in ((3,"hit"),(4,"observed_hit")):
                tile(i,[sum(int(r[k]) for r in group) if all(r[k] for r in group) else None for group in by_seed])
            if row["recovered"]=="True":
                ax.add_patch(Rectangle((start+2.82-.45,b-.7-.45),1.84,.90,fill=False,ec=blue,lw=1.8))
    ax=fig.add_axes([.72,.20,.235,.55])
    ax.set_title("Seats across 48 menus",fontsize=13,color=ink,weight="bold",pad=12)
    seeds=totals["seeds"]
    values=[seeds[0][k] for k in ("minus12","plus12","plus32")]
    labels=["Fixed −12","Fixed +12","Fixed +32"]
    colors=[dim]*3
    for metric,key,color in (("hit","Pick",blue),("observed_hit","Replay",teal)):
        scores=[r["hits" if metric=="hit" else "sub_hits"] for r in seeds]
        if all(x is not None for x in scores):
            if len(set(scores))==1:
                values.append(scores[0])
                labels.append(key)
                colors.append(color)
            else:
                values.extend(scores)
                labels.extend(f"{key} {i}" for i in range(3))
                colors.extend([color]*3)
    values.append(seeds[0]["possible"])
    colors.append("#99AAB8")
    labels.append("Any winner")
    ax.barh(range(len(values)),values,color=colors,height=.57)
    ax.set_yticks(range(len(values)),labels,fontsize=10)
    ax.set_xlim(0,52)
    ax.set_xticks([0,12,24,36,48])
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#E2E7EB",lw=.8)
    ax.tick_params(length=0,pad=5,colors=dim)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for i,n in enumerate(values):
        ax.text(n+.8,i,str(n),va="center",fontsize=10,weight="bold",color=ink)
    fig.text(.045,.105,"Tiles count seats out of three. Pick uses pre-pickup sensors. Replay uses future grip observations for diagnosis only.",fontsize=10,color=ink)
    fig.text(.045,.052,"Blue outlines mark repeated +32 misses recovered by +12 in every seed and repeat. Any winner counts menus with at least one seat.",fontsize=9.6,color=dim)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=135)
    plt.close(fig)
    checked_save(REPORT/"replication.png",buf.getvalue())


if __name__=="__main__":
    main()
