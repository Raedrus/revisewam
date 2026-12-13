"""Show every registered reset, including starts with no seated alternative."""
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from training.revision_discovery.data import checked_save
from .report import join
from .study import REPORT
from .endpoints import LIMIT, N


def draw():
    rows, _, _ = join()
    ink, muted, alert = "#142e44", "#4a6376", "#9b5709"
    colors = {"seated":"#007c72", "failed":"#ad3c48", "partial_seat":"#7351a1"}
    markers = {"seated":"o", "failed":"X", "partial_seat":"D"}
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":ink,
                         "xtick.color":muted, "ytick.color":muted, "axes.labelcolor":ink})
    fig = plt.figure(figsize=(12.5, 6.6), facecolor="white")
    ax = fig.add_axes((.098, .40, .865, .415))
    grid = fig.add_axes((.098, .125, .865, .185))
    for a in (ax, grid):
        a.spines[:].set_visible(False)
        a.set_xlim(.5,N+.5)
        a.tick_params(length=0, pad=8)
        a.set_xticks(range(1,N+1))
        for i in range(2,N+1,2):
            a.axvspan(i-.5, i+.5, color="#f2f6f9", zorder=0)
    fig.text(.055,.928,"Gripper tracking error three seconds into PLACE",size=19,weight="bold")
    fig.text(.055,.873,"+32 mm grasp    /    24 fresh resets    /    Fixed right rack and close pickup stop",
             size=11,color=muted)
    ax.set_ylabel("Horizontal error (mm)",labelpad=12,size=11)
    ax.set_xticklabels([])
    top=max(.8,max((r["xy_mm"] or 0 for r in rows),default=0)*1.12)
    ax.set_ylim(0,top)
    ax.grid(axis="y", color="#dee7ed", lw=.8)
    ax.axhline(LIMIT,color=alert,lw=1.6,ls=(0,(5,3)))
    for i,r in enumerate(rows,1):
        if r["available"] and r["released"]:
            ax.scatter(i,r["xy_mm"],color=colors[r["grade"]],marker=markers[r["grade"]],
                       s=112,edgecolor="white",linewidth=1,zorder=4)
        else:
            ax.text(i,.02,"–",ha="center",color=muted)
        for y,field in enumerate(("grade","plus12","minus12")):
            status=r[field]
            grid.scatter(i,y,color=colors[status],marker=markers[status],s=80)
    grid.set_ylim(-.5,2.5)
    grid.set_yticks([0,1,2],["+32 mm","+12 mm","−12 mm"])
    grid.set_xlabel("Fresh reset",labelpad=10,size=11)
    fig.text(.098,.337,"Final seating by grasp",size=11,weight="bold")
    labels = {"seated":"Seated", "failed":"Failed", "partial_seat":"Partial"}
    handles = [Line2D([],[],ls="", color=colors[k], marker=markers[k], markersize=8,
                      label=labels[k]) for k in colors if any(r[f]==k for r in rows
                      for f in ("grade","plus12","minus12"))]
    handles.append(Line2D([],[],ls="--",color=alert,label=f"Warning at {LIMIT:.2f} mm"))
    fig.legend(handles=handles,loc="center right",bbox_to_anchor=(.967,.345),
               ncol=len(handles),frameon=False,fontsize=10,columnspacing=1.5,handletextpad=.5)
    buf = BytesIO()
    fig.savefig(buf,format="png",dpi=145)
    plt.close(fig)
    checked_save(REPORT/"step90.png",buf.getvalue())


if __name__ == "__main__":
    draw()
