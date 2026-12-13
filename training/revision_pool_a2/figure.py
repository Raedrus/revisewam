"""Display all eight registered angle comparisons and both nuisance checks."""
import csv,io
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from training.revision_discovery.data import checked_save
from .protocol import REPORT


def main():
    with (REPORT/"contrasts.csv").open() as f:
        rows=list(csv.DictReader(f))
    ink="#173349"
    slate="#4c6373"
    teal="#027a71"
    red="#bb5524"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.labelcolor":slate,"xtick.color":slate,"ytick.color":slate,
                         "axes.edgecolor":"#c7d4da"})
    fig=plt.figure(figsize=(12,6.6),facecolor="white")
    fig.text(.043,.924,"The support shifted pitch in all eight comparisons",weight="bold",fontsize=20)
    fig.text(.044,.864,"Each point shows the change from the centered green stop, using three repeats per condition. All 96 carries arrived.",
             fontsize=11,color=slate)
    fig.text(.045,.79,"●   Arrival",color=teal,weight="bold",size=11)
    fig.text(.182,.79,"○   Lift",color=teal,weight="bold",size=11)
    fig.text(.28,.79,"◆   Color-only control at arrival",color=red,weight="bold",size=11)
    fig.text(.59,.79,"Shading shows the range allowed for the control.",color=slate,size=10)
    for x,k,title,lim,span in ((.134,"raised","Raised support  ·  pitch",.6,(-4.95,1.9)),
                                 (.575,"offset","Off-center stop  ·  yaw",.3,(-.92,.92))):
        ax=fig.add_axes([x,.231,.38,.437])
        a=[r for r in rows if r["mode"]==k]
        ax.set_xlim(*span)
        ax.set_ylim(-.6,7.6)
        ax.axvspan(-lim,lim,color="#eaf0f3")
        ax.axvline(0,lw=1,c="#8293a0")
        ax.axhline(3.5,color="#a5b5bc",lw=1)
        for i,r in enumerate(a):
            y=7-i
            v,w,c=[float(r[j]) for j in ("lift","arrival","color")]
            ax.plot([v,w],[y,y],color=teal,lw=1.6)
            ax.scatter(v,y,facecolor="white",edgecolor=teal,s=65,lw=1.6,zorder=3)
            ax.scatter(w,y,color=teal,s=26,zorder=4)
            ax.scatter(c,y-.13,marker="D",s=37,color=red,zorder=4)
        ax.set_title(title,weight="bold",size=13,color=ink,pad=12)
        ax.set_yticks(range(8),[f"B{r['block']}   ·   {r['gap']} mm" for r in a[::-1]] if k=="raised" else [])
        ax.tick_params(length=0,pad=7)
        ax.set_xlabel("Change in estimated angle (degrees)",labelpad=8)
        ax.grid(axis="x",color="#d6e0e5",lw=.5)
        ax.set_axisbelow(True)
    fig.text(.045,.094,"The pitch control exceeded ±0.6° in six of eight pairs. Neither intervention passed the full qualification rule.",
             weight="bold",size=11)
    fig.text(.045,.045,"B1–B4 are independent starting layouts. The two gaps share each layout. Angles come from calibrated wrist silhouettes.",
             color=slate,size=10)
    buf=io.BytesIO()
    fig.savefig(buf,dpi=135)
    plt.close(fig)
    checked_save(REPORT/"angles.png",buf.getvalue())


if __name__=="__main__":
    main()
