"""Render the broad +32 runs. No averaging across unequal decision times."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from .compare import labels
from .sensors import read,verify,ROOT,REPORT,OUT,checked_save


def run():
    verify(ROOT,read(OUT/"lock.json")["sources"])
    data=read(OUT/"features.json")
    y=labels(data)
    colors={1:"#00796F",0:"#C04A22"}
    ink="#142F43"
    light="#53687A"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":light,"xtick.color":light,"ytick.color":light,
                         "axes.edgecolor":"#BAC8CF","axes.spines.right":False,"axes.spines.top":False})
    fig=plt.figure(figsize=(12,7.25),facecolor="white")
    fig.text(.075,.935,"The gripper paths diverged before release",size=22,weight="bold")
    fig.text(.075,.887,"Right IO rack  /  +32 mm pickup  /  12 recorded runs  /  30 Hz",color=light,size=12)
    handles=[Line2D([0],[0],color=colors[k],lw=2,marker=("o" if k else "D"),
                    label=("Seated (6)" if k else "Missed (6)")) for k in (1,0)]
    fig.legend(handles=handles,ncol=2,loc="upper right",bbox_to_anchor=(.97,.918),frameon=False)
    ax=fig.add_axes([.086,.496,.865,.315])
    t=np.arange(70,114)
    ax.axvspan(89,92,color="#E7EFF3",zorder=0)
    for r,k in zip(data,y,strict=True):
        xy=np.array([r["series"][i]["xy"] for i in t])
        ax.plot(t,xy,color=colors[k],lw=1.6,alpha=.82,ls="-" if k else "--")
        ax.scatter(90,xy[20],s=25,color=colors[k],marker="o" if k else "D",edgecolor="white",lw=.4,zorder=5)
    ax.set_xlim(70,113)
    ax.set_ylim(0,2.15)
    ax.set_ylabel("Horizontal error (mm)")
    ax.set_xlabel("Steps since PLACE began")
    ax.set_xticks([70,75,80,85,90,95,100,105,110,113])
    ax.grid(axis="y",color="#E4EAEE",lw=.65)
    ax.set_axisbelow(True)
    ax.text(89.25,1.87,"Step 90  ·  3.0 s",fontsize=11,weight="bold")
    ax.annotate("First opening decision",xy=(113,.91),xytext=(112,.31),ha="right",color=light,fontsize=10,
                arrowprops=dict(arrowstyle="->",color=light,connectionstyle="arc3,rad=.2"))
    for i,(title,values,limits) in enumerate([
            ("Lift  ·  wrist offset",[r["lift"]["offset"] for r in data],(9.25,11.05)),
            ("Step 90  ·  horizontal error",[r["series"][90]["xy"] for r in data],(0,.9)),
            ("Opening decision  ·  error",[r["series"][r["decision"]]["xy"] for r in data],(.8,2.05))]):
        ax=fig.add_axes([.085+.301*i,.178,.257,.167])
        ax.set_title(title,fontsize=11,loc="left",fontweight="bold",pad=9)
        ax.set_xlim(*limits)
        ax.set_ylim(-.55,1.55)
        ax.set_yticks([1,0],["Seat","Miss"] if i==0 else ["",""])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#D9E2E8")
        for k in (0,1):
            vals=np.sort(np.asarray(values)[y==k])
            occupied=[]
            for val in vals:
                for shift in (0,.19,-.19,.38,-.38):
                    if not any(abs(val-x)<(limits[1]-limits[0])*.046 and abs(shift-z)<.18 for x,z in occupied):
                        break
                occupied.append((val,shift))
                ax.scatter(val,k+shift,color=colors[k],marker="o" if k else "D",s=65,edgecolor="white",lw=.7,zorder=4)
        ax.set_xlabel("mm",labelpad=1)
    fig.text(.075,.048,"Each mark is one run. Error is measured from the controller’s visual target. Opening decisions occurred at step 113 or 180.",
             color=light,fontsize=10)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=140)
    checked_save(REPORT/"timing.png",buf.getvalue())
    plt.close(fig)


if __name__=="__main__":
    run()
