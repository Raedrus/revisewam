"""Within-exposure diagnostics. Repeats and seeds stay within each reset group."""
import numpy as np
from .contracts import check,REPORT,load,digest
from .cohorts import receipt
from .plots import setup,plt,INK,BLUE,GREEN,RUST,LIGHT,MUTED,save

MODES=("original","structural","static_recurrent","blind_recurrent","recurrent")


def summarize(info,mode,h):
    rows=[v["modes"][mode] for v in info["seeds"].values()]
    def ratio(t):
        return t[h]["matches"]/t[0]["eligible"] if t[0]["eligible"] else None
    total=[ratio(r["all"]) for r in rows]
    groups=sorted(rows[0]["by_group"])
    check(all(sorted(r["by_group"])==groups for r in rows),"Unpaired histories")
    by_group={k:float(np.mean([ratio(r["by_group"][k]) for r in rows])) for k in groups}
    return dict(windows=info["usable"],draws=len(groups),draw_average=float(np.mean(list(by_group.values()))),
        by_draw=by_group,micro=float(np.mean(total)),by_seed=total,
        boundary=[ratio(r["boundary"]) for r in rows])


def aggregate():
    out={}
    for j in range(3):
        file=REPORT/f"window-audit-{j}.json"
        a=load(file)
        result={}
        for k in MODES:
            result[k]=[summarize(a,k,i) for i in (1,2)]
        out[str(j)]=dict(source=digest(file),windows=a["usable"],boundary=a["boundary"],
                     groups=a["groups"],modes=result)
    receipt(REPORT/"window-summary.json",dict(diagnostic_only=True,stages=out))
    return out


def plot(d):
    setup()
    fig=plt.figure(figsize=(12.8,6.35))
    fig.text(.038,.919,"Can the model predict the policy’s next two commands?",weight="bold",fontsize=19)
    fig.text(.038,.859,"Offline diagnostic   /   One camera exposure per three commands   /   Frozen policies and dynamics",color=MUTED)
    labels=["Original model","Rebuild pose and velocity","Update memory, static joints",
            "Update memory, blind dynamics","Update memory, action dynamics"]
    for j,skill in enumerate(("GRASP","CARRY","PLACE")):
        ax=fig.add_axes([.258+.245*j,.287,.208,.445])
        x=d[str(j)]
        ax.set_title(f"{skill}    ·    {x['windows']:,} windows",loc="left",pad=14,fontsize=11.5)
        for i,k in enumerate(MODES):
            a,b=[m["draw_average"]*100 for m in x["modes"][k]]
            y=4-i
            ax.barh(y,a,height=.49,color="#B9D4EB")
            ax.barh(y,b,height=.49,color=GREEN)
            ax.text(a+1.7,y,f"{a:.1f}",va="center",ha="left",fontsize=9,color=INK)
        ax.set_yticks(np.arange(5)[::-1],labels if j==0 else [""]*5,fontsize=10)
        ax.tick_params(axis="y",pad=10)
        ax.set_xticks([0,25,50,75,100],["0","25","50","75","100%"],fontsize=9)
        ax.set_xlim(0,112)
        ax.grid(axis="x",color=LIGHT)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="#B9D4EB",label="Matched through command two"),
        Patch(facecolor=GREEN,label="Matched through command three")],ncol=2,
        loc="lower center",bbox_to_anchor=(.57,.143),frameon=False)
    fig.text(.038,.103,"Numbers show second-command agreement. Both bars divide by all eligible windows. Each reset draw counts equally, averaging three seeds.",fontsize=10,color=MUTED)
    fig.text(.038,.049,"The actor generates every command. No future images enter the prediction. These are command matches, with no task credit or policy updates.",fontsize=10,color=MUTED)
    save(fig,"recurrent-diagnostic")


if __name__=="__main__":
    plot(aggregate())
