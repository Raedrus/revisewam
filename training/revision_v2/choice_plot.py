"""Two layouts and all recorded outcomes on the same eight reset draws."""
import io
from matplotlib.patches import Rectangle
from .plots import plt,setup,GREEN,BLUE,INK,LIGHT,MUTED,RUST,save
from .contracts import REPORT,digest,check,load


def plot():
    setup()
    result=load(REPORT/"audit_only/choice-analysis.json")
    check(result["physical"]==digest(REPORT/"audit_only/choice.json") and
        result["matched_draws"]==list(range(8)) and result["matched"]==16,"Full panel required")
    panels={(r["draw"],r["layout"]):r for r in result["panels"]}
    fig=plt.figure(figsize=(13.4,7))
    fig.text(.034,.92,"Which pickup did the planner choose?",weight="bold",fontsize=20)
    fig.text(.034,.863,"Old-task simulation    /    Eight reset draws in both layouts    /    All 48 alternatives executed once",color=MUTED)
    ax=fig.add_axes([.044,.186,.45,.614])
    ax.set(xlim=(-1.22,6.72),ylim=(-1.0,9.5))
    ax.set_axis_off()
    ax.text(-1.11,7.72,"Draw",fontsize=11,color=MUTED)
    for i,code in enumerate(("IO","OI")):
        x=3.45*i
        ax.text(x+1.42,8.82,f"Rack {code}",ha="center",fontsize=13,weight="bold")
        for j,offset in enumerate(("−12","+12","+32")):
            ax.text(x+j+.43,7.72,offset,ha="center",fontsize=10,color=MUTED)
        for k in range(8):
            y=6.57-.93*k
            p=panels[k,code]
            if i==0:
                ax.text(-.75,y+.32,str(k),va="center",ha="center",fontsize=11)
            for j,v in enumerate(p["y"]):
                chosen=p["indices"]["core"]==j
                ax.add_patch(Rectangle((x+j,y),.87,.655,facecolor=GREEN if v else "#EDF1F4",
                             edgecolor=INK if chosen else "none",lw=2 if chosen else 0))
                if v:
                    ax.text(x+j+.435,y+.33,"Pass",fontsize=9,ha="center",va="center",
                               weight="bold",color="white")
    ax.text(-1.11,-.67,"Goal offset in mm",fontsize=10,color=MUTED)
    for n,(color,edge,name) in enumerate(((GREEN,"none","Seat"),("#EDF1F4","none","Miss"),("white",INK,"Chosen"))):
        x=1.32+1.63*n
        ax.add_patch(Rectangle((x,-.78),.32,.4,facecolor=color,edgecolor=edge,lw=1.8))
        ax.text(x+.43,-.6,name,va="center",fontsize=10,color=INK)
    data=result["metrics"]
    methods=(("core","Full planner"),("no_grasp","Without GRASP prefix"),("no_carry","Without CARRY prefix"),
             ("constant_1","Fixed +12 mm"),("direct_q","Direct scorer"),("no_place","Without PLACE prefix"),
             ("endpoint","Endpoints only"),("direct","Direct grip forecast"),("retrieval","Direct retrieval"),
             ("empty","No memory"))
    ax=fig.add_axes([.69,.249,.25,.495])
    ax.set(xlim=(0,6.6),ylim=(-.6,len(methods)-.15))
    ax.set_yticks(range(len(methods)),[a[1] for a in methods][::-1],fontsize=10)
    ax.tick_params(axis="y",pad=12)
    ax.set_xticks(range(7),[str(v) for v in range(7)],fontsize=9)
    ax.grid(axis="x",color=LIGHT)
    fig.text(.559,.778,"First-choice physical seats out of 16 starts",weight="bold",fontsize=12)
    for j,(name,label) in enumerate(methods[::-1]):
        value=data[name]["success"]
        c=GREEN if name=="core" else BLUE if name.startswith("no_") else MUTED
        ax.barh(j,value,height=.53,color=c)
        ax.text(value+.11,j,str(value),fontsize=10,color=INK,va="center")
    ax.axvline(6,color=RUST,lw=1.3,ls="--")
    fig.text(.642,.172,"Best attainable on this three-goal panel    6 / 16",color=RUST,fontsize=10,weight="bold")
    fig.text(.034,.109,"Only draw 0 required opposite successful choices. The planner chose +12 mm for both racks. Ten starts had no successful tested goal.",fontsize=10.4,color=MUTED)
    fig.text(.034,.059,"Each outlined cell is an action chosen before motion. All measured outcomes remain in the denominator. Results are descriptive development evidence.",fontsize=10.4,color=MUTED)
    save(fig,"first-choice")


if __name__=="__main__":
    plot()
