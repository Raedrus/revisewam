"""Development counts, kept separate by seed, with every menu visible."""
import csv,io
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from .common import REPORT,COMMANDS
from training.revision_discovery.data import checked_save


def rows(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    ink="#142f46"
    teal="#00796e"
    muted="#4a6175"
    banana="#ffe1a7"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink})
    fig=plt.figure(figsize=(12,6.0),facecolor="white")
    fig.text(.035,.916,"What changed after one batch of feedback?",fontsize=21,weight="bold")
    fig.text(.036,.85,"Six new conditions × four repeats. All policies chose before execution. Each command ran on its own reset.",fontsize=11,color=muted)
    fig.text(.036,.75,"Seats on 22 complete menus",weight="bold",fontsize=14)
    a=fig.add_axes([.035,.195,.43,.48])
    a.set_xlim(0,6)
    a.set_ylim(-.55,6.6)
    a.axis("off")
    policies={r["policy"]:r for r in rows("policies.csv")}
    keys=[("Frozen v3","v3"),("DINOv2 · archive only","A/dino/coupled2"),
          ("DINOv2 · with feedback","B/dino/coupled2"),("Without task loss","B/dino/no_task2"),
          ("Without pair loss","B/dino/no_pair2"),("Direct outcome model","B/dino/outcome")]
    for i in range(3):
        a.text(3.45+i,6.12,"Seed "+str(i),ha="center",size=10,color=muted)
    for k,(name,key) in enumerate(keys):
        y=5-k
        a.text(.03,y,name,va="center",fontsize=11,weight="bold" if k in (0,2) else "normal")
        for i in range(3):
            value=int(policies[f"{key}/{i}"]["seats_22"])
            bg=teal if value==17 else "#dcebe9" if value>=14 else "#eef2f6"
            a.add_patch(Rectangle((i+3.0,y-.40),.9,.8,color=bg))
            a.text(3.45+i,y,str(value),weight="bold",color="white" if value==17 else ink,va="center",ha="center",size=12)
    fig.text(.536,.75,"Where could v3 improve?",weight="bold",fontsize=14)
    menus=rows("menus.csv")
    v3={r["scene"]:r for r in rows("choices.csv") if r["policy"]=="v3/0"}
    ax=fig.add_axes([.535,.195,.44,.48])
    ax.set_xlim(-2.3,4.1)
    ax.set_ylim(-.55,6.6)
    ax.axis("off")
    for i in range(4):
        ax.text(i+.5,6.12,"Run "+str(i+1),size=10,ha="center",color=muted)
    for r in menus:
        x,y=int(r["repeat"]),5-int(r["condition"])
        if not x:
            ax.text(-2.28,y,f"{6-y}   {r['layout']}  ·  {r['pickup']}",va="center",fontsize=11)
        if v3[r["scene"]]["outcome"]=="seated":
            color,txt=teal,"Seat"
        elif any(r[str(c)]=="seated" for c in COMMANDS):
            color,txt=banana,"+12 wins"
        else:
            color,txt="#e5eaf0","No seat"
        if r["complete"]=="0":
            txt+="*"
        ax.add_patch(Rectangle((x+.035,y-.40),.93,.8,color=color))
        ax.text(x+.5,y,txt,ha="center",va="center",color="white" if color==teal else ink,fontsize=9,weight="bold")
    fig.text(.036,.104,"The two-coordinate model tied v3. Four misses had no observed winner. Only one had a successful alternative.",size=11,weight="bold")
    fig.text(.036,.045,"* One unchosen result is missing. Both policies seated on these two runs. One other seat lacks a full motion trace.",size=10,color=muted)
    buf=io.BytesIO()
    fig.savefig(buf,dpi=135)
    plt.close(fig)
    checked_save(REPORT/"feedback.png",buf.getvalue())


if __name__=="__main__":
    main()
