"""Plot the declared development screen and physical ambiguity."""
import csv,io
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from .common import REPORT,checked_save


def read_rows(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    ink="#173346"
    slate="#496375"
    teal="#007a73"
    ochre="#bd5726"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":slate,
                         "xtick.color":slate,"ytick.color":slate,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#b2c3ce"})
    fig=plt.figure(figsize=(12.9,6.5),facecolor="white")
    fig.text(.036,.924,"Which hand differences could the robot anticipate?",fontsize=21,weight="bold")
    fig.text(.037,.865,"Pool A   /   144 reference pickups   /   36 development pickups   /   frozen DINOv2 and v3",size=11,color=slate)
    fig.text(.037,.769,"Prediction gain over the reference mean",size=13,weight="bold")
    fig.text(.635,.769,"Pitch varies with depth",size=13,weight="bold")
    screen={(x["metric"],x["control"]):float(x["raw_development_gain1"])*100 for x in read_rows("screen.csv")}
    a=fig.add_axes([.165,.228,.405,.42])
    targets=["gap_mm","asymmetry_mm","height_px","depth_mm","pitch_deg","yaw_deg","roll_deg"]
    names=["Jaw opening","Finger asymmetry","Visible tab height","Depth *","Pitch *","Yaw *","Roll *"]
    a.set_xlim(-94,110)
    a.set_ylim(-.6,6.6)
    a.set_yticks(range(7),names[::-1],fontsize=10)
    a.set_xticks([-75,-50,-25,0,25,50,75,100])
    a.xaxis.set_major_formatter(PercentFormatter(100))
    a.grid(axis="x",color="#e5ebee",lw=.8)
    a.spines["left"].set_visible(False)
    a.axvline(0,c=ink,lw=1)
    a.tick_params(length=0,pad=7,labelsize=9)
    for i,k in enumerate(targets[::-1]):
        x,y=[screen[k,m] for m in ("cell","same_stop")]
        a.plot([x,y],[i,i],c="#bdd0db",lw=2,zorder=1)
        a.scatter(x,i,s=75,c=teal,zorder=3)
        a.scatter(y,i,s=70,marker="D",c=ochre,zorder=3)
    a.scatter([],[],c=teal,label="Command + destination")
    a.scatter([],[],marker="D",c=ochre,label="Also match the stop")
    a.legend(loc="lower center",bbox_to_anchor=(.44,1.035),ncol=2,fontsize=9.4,
             frameon=False,handletextpad=.35,columnspacing=1)
    a.set_xlabel("Positive values mean lower error",fontsize=10,labelpad=9)
    b=fig.add_axes([.68,.228,.279,.42])
    rows=read_rows("measurements.csv")
    for k,marker,color in (("close","o",ochre),("far","^",teal),("free","s","#526693")):
        r=[x for x in rows if x["stop"]==k and x["valid"]=="True"]
        b.scatter([float(x["depth_mm"]) for x in r],[float(x["pitch_deg"]) for x in r],s=34,
                  c=color,marker=marker,alpha=.85,label=k.capitalize(),edgecolors="white",lw=.45)
    b.grid(color="#e5ebee")
    b.set_axisbelow(True)
    b.set_xlabel("Estimated depth relative to fingertip (mm)",fontsize=9.8,labelpad=9)
    b.set_ylabel("Estimated pitch (degrees)",fontsize=10)
    b.tick_params(labelsize=9)
    b.legend(loc="lower center",bbox_to_anchor=(.5,1.035),ncol=3,fontsize=9.4,frameon=False,
             handletextpad=.35,columnspacing=1)
    fig.text(.036,.079,"* Full-wrist estimates use 24 development views. The scatter shows all 120 usable views across both splits.",size=10,color=slate)
    fig.text(.036,.037,"The other 60 silhouettes were clipped. The estimated angles are image diagnostics. Pool A contains no seating outcomes.",size=10,color=slate)
    buf=io.BytesIO()
    fig.savefig(buf,dpi=125)
    plt.close(fig)
    checked_save(REPORT/"observability.png",buf.getvalue())


if __name__=="__main__":
    main()
