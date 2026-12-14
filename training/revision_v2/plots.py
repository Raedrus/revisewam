"""Rebuild development plots from sealed receipts with independent denominators."""
import argparse
import io
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from .contracts import REPORT,load,digest,publish,check

INK="#142D3D"
GREEN="#087F72"
BLUE="#275A97"
MUTED="#536D7B"
LIGHT="#DDE7EB"
RUST="#AB491F"


def setup():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titleweight":"bold",
                 "axes.spines.left":False,"axes.spines.right":False,"axes.spines.top":False,
                 "axes.spines.bottom":False,"text.color":INK,"axes.labelcolor":INK,
                 "xtick.color":MUTED,"ytick.color":INK,"axes.titlecolor":INK,
                 "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})


def save(fig,name):
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=160,facecolor="white")
    body=buf.getvalue()
    f=REPORT/(name+".png")
    if not f.exists():
        publish(f,body)
    check(digest(body)==digest(f),"Plot differs from archived graphic")
    plt.close(fig)


def bars(ax,labels,x,maxn,colors):
    y=np.arange(len(labels))[::-1]
    ax.barh(y,np.full(len(y),maxn),color="#F0F4F6",height=.56)
    ax.barh(y,x,color=colors,height=.56)
    ax.set_xlim(0,maxn*1.19)
    ax.set_yticks(y,labels,fontsize=10)
    ax.set_xticks([])
    ax.tick_params(axis="y",pad=9)
    for pos,n in zip(y,x):
        ax.text(maxn*1.035,pos,str(n),va="center",fontsize=11,fontweight="bold")


def qualifications():
    setup()
    report=load(REPORT/"actor_qualify-0-6.json")
    summary=report["metrics"]
    physical=load(REPORT/"audit_only/actor_qualify-0-6.json")
    check(physical["closed"]==digest(REPORT/"actor_qualify-0-6.json"),"Grade binding")
    scores=load(REPORT/"audit_only/skill-comparison.json")["arms"]
    fig=plt.figure(figsize=(12,5.75))
    fig.text(.038,.915,"Where the learned sequence loses placements",weight="bold",fontsize=19)
    fig.text(.038,.847,"ReviseWAM 2.0.1   /   Old-task simulation   /   Assigned pickup goals",fontsize=11,color=MUTED)
    ax=fig.add_axes([.17,.225,.3,.51])
    ax.set_title("A    Qualification    ·    42 attempts",loc="left",pad=11,fontsize=12)
    keys=["lift","arrived","placed","released","visual_wins"]
    bars(ax,["Lift","Arrival","Withdrawal","Opening","Visual seat","Physical pass"],
         [summary[k] for k in keys]+[physical["unaided"]],summary["attempts"],[BLUE]*4+[RUST,GREEN])
    ax=fig.add_axes([.685,.225,.265,.51])
    ax.set_title("B    Physical passes    ·    16 per arm",loc="left",pad=11,fontsize=12)
    choices=("teacher","time_replay","selected","bc04","one00","blind_grasp","blind_carry","blind_place")
    labels=["Demonstrator","Time replay","Selected actor","Before correction","Single-step imitation",
            "GRASP view fixed","CARRY view fixed","PLACE view fixed"]
    bars(ax,labels,[scores[k]["physical"] for k in choices],16,[MUTED,MUTED,GREEN,BLUE,BLUE,BLUE,BLUE,BLUE])
    fig.text(.038,.125,"A    Six reset draws. Three visual seats failed the final jaw-clearance check. Opening and withdrawal are separate counts.",
             fontsize=10,color=MUTED)
    fig.text(.038,.064,"B    Two independent draws crossed with both layouts and four goals. All failures count. These comparisons are descriptive.",
             fontsize=10,color=MUTED)
    save(fig,"qualification")


def model_results():
    setup()
    g=load(REPORT/"model-summary.json")["seeds"]
    names=("GRASP","CARRY","PLACE")
    metrics=(("arm_mae_mrad","Next joint error  (mrad)"),("tip_mm","Next tip error  (mm)"),
              ("gap_mae_mm","Next jaw-gap error  (mm)"))
    fig,axes=plt.subplots(1,3,figsize=(12.8,5.45))
    fig.subplots_adjust(top=.71,bottom=.25,left=.067,right=.978,wspace=.33)
    fig.text(.04,.907,"Do issued commands improve motion prediction?",fontsize=18,weight="bold")
    fig.text(.04,.833,"Held-out sensor transitions   /   Three training seeds   /   Log scale, lower is better",color=MUTED)
    for j,(metric,title) in enumerate(metrics):
        ax=axes[j]
        for i,(name,c) in enumerate(zip(("action","blind","persistence"),(GREEN,BLUE,MUTED))):
            ys=np.array([[x["step"][str(k)][name][metric] for k in range(3)] for x in g.values()])
            xx=np.arange(3)+.18*(i-1)
            ax.vlines(xx,ys.min(0),ys.max(0),lw=2,color=c)
            ax.scatter(xx,ys.mean(0),s=48,c=c,label=["Command input","Command removed","No change"][i],zorder=4)
        ax.set_xticks(range(3),names,fontsize=10)
        ax.set_xlim(-.45,2.45)
        ax.set_yscale("log")
        ax.set_title(title,loc="left",pad=10,fontsize=11)
        ax.grid(axis="y",which="major",color=LIGHT)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.09),ncol=3,frameon=False)
    fig.text(.04,.045,"Points give seed means. Vertical spans show the seed range. These are ordinary transitions, distinct from the command-intervention study.",fontsize=9.5,color=MUTED)
    save(fig,"motion-prediction")


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("target",choices=("skills","effects"))
    cfg=arg.parse_args()
    (qualifications if cfg.target=="skills" else model_results)()
