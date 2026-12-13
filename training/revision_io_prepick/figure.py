"""Read the locked diagnostic rows, with no post-pickup signal."""
import csv
import io
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from training.revision_discovery.data import checked_save
from .sensors import REPORT, ROOT, OUT, read, verify


def draw():
    verify(ROOT,read(OUT/"results-lock.json"))
    with (REPORT/"dino-neighbors.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (REPORT/"current.csv").open() as f:
        starts = {r["reset"]:r for r in csv.DictReader(f)}
    rows.sort(key=lambda r:int(r["winner"]))
    ink, gray, shade = "#172f46","#50667c","#eef3f7"
    colors = {"12":"#087766","32":"#365ba8"}
    fig = plt.figure(figsize=(11,6.2),facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.axis("off")
    def label(x,y,t,size=10,align="center",c=ink,weight="normal"):
        ax.text(x,y,t,va="center",ha=align,fontsize=size,color=c,weight=weight)
    label(.055,.935,"The frozen models chose +32 on every start",19,"left",ink,"bold")
    label(.055,.872,"Eleven starts with one successful grasp   /   Earlier matches use the frozen DINOv2 workspace features",11,"left",gray)
    for x,t in zip([.09,.23,.415,.60,.763,.892],["Reset","Sole winner","Closest earlier reset","Earlier winner","v3 pick","Revised pick"]):
        label(x,.788,t,10,c=gray,weight="bold")
    for i,r in enumerate(rows):
        y=.727-i*.054
        if i%2==0:
            ax.axhspan(y-.026,y+.026,xmin=.05,xmax=.95,color=shade,lw=0)
        label(.09,y,r["reset"])
        for x,k in ((.23,"winner"),(.60,"earlier_winner")):
            label(x,y,"+"+r[k],11,c=colors[r[k]],weight="bold")
        label(.415,y,r["earlier"])
        for x,k in ((.763,"v3"),(.892,"revised")):
            vals={starts[r["reset"]][f"{k}_pick_{s}"] for s in range(3)}
            assert len(vals)==1
            v=vals.pop()
            label(x,y,"+"+v,11,c=colors[v])
    ax.plot([.05,.95],[.538,.538],color="#b3c1c9",lw=1.3)
    label(.055,.105,"Three +12 matches all trace to earlier reset 6. That same example also matched reset 24, where +32 won.",10.5,"left",ink,"bold")
    label(.055,.054,"Earlier winners were compared after distances were sealed. Neither model received those labels.",10,"left",gray)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=140)
    plt.close(fig)
    checked_save(REPORT/"prepick.png",buf.getvalue())


if __name__ == "__main__":
    draw()
