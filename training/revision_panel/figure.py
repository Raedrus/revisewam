"""Show each qualified or failed contrast and matched first-choice performance."""
import io
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from training.revision_discovery.data import checked_save
from .protocol import REPORT,REGIMES,COMMANDS,read
from .results import rows


def main():
    conditions={(x["regime"],int(x["draw"])):x for x in rows("conditions.csv")}
    totals=rows("totals.csv")
    names={"IO_free":"IO   ·   free","OI_free":"OI   ·   free","IO_close":"IO   ·   0.8 mm",
           "IO_16":"IO   ·   16 mm","OI_16":"OI   ·   16 mm","IO_4":"IO   ·   4 mm"}
    ink="#14334D"
    slate="#536B7E"
    green="#087467"
    blue="#365BB3"
    colors=["#EDF1F4","#F9DDB0","#9DD8CB",green]
    fig=plt.figure(figsize=(13,6.35),facecolor="white")
    ax=fig.add_axes([.035,.14,.945,.62])
    ax.set_xlim(-3.1,24.4)
    ax.set_ylim(6.4,-1.65)
    ax.axis("off")
    def label(x,y,s,size=10,color=ink,bold=False,align="center"):
        ax.text(x,y,s,fontsize=size,color=color,fontweight="bold" if bold else "normal",
                va="center",ha=align)
    fig.text(.04,.925,"Which choices should a forecast repair preserve?",fontsize=20,weight="bold",color=ink)
    fig.text(.04,.862,"Phase 3A    /    Six matched draws    /    Three independent resets per command    /    Frozen v3",fontsize=12,color=slate)
    label(-3,-.59,"Setup",10,slate,True,"left")
    for j in range(6):
        x=2.82*j
        label(x+1,-1.26,f"Draw {j+1}",10,ink,True)
        for i,c in enumerate(COMMANDS):
            label(x+.2+i*.8,-.65,f"{c:+d}".replace("-","−"),9,slate)
    right=[17.7,19.5,21.35,23.25]
    label(20.5,-1.26,"Seats out of 18 menus",11,ink,True)
    for x,name in zip(right,["Pick","Replay","Fixed*","Any"]):
        label(x,-.65,name,9,slate,True)
    for k,regime in enumerate(REGIMES):
        y=k+.10
        label(-3,y,names[regime],10,ink,True,"left")
        for j in range(6):
            row=conditions[regime,j+1]
            x=2.82*j
            for i,z in enumerate(["minus12","plus12","plus32"]):
                v=int(row[z])
                pos=x+.2+i*.8
                ax.add_patch(Rectangle((pos-.38,y-.35),.76,.7,lw=0,color=colors[v]))
                label(pos,y,v,10,"white" if v==3 else ink,True)
            if row["corrected"]=="True":
                ax.add_patch(Rectangle((x-.22,y-.405),2.44,.81,lw=1.8,fill=False,edgecolor=blue))
        regs=[r for r in totals if r["regime"]==regime]
        for x,z,col in zip(right,["chosen","sub_hits","best_fixed","possible"],[ink,blue,slate,green]):
            vals=[int(r[z]) for r in regs if r[z]!=""]
            t="–" if len(vals)<3 else str(min(vals)) if min(vals)==max(vals) else f"{min(vals)}–{max(vals)}"
            label(x,y,t,12,col,True)
        if k in (2,4):
            ax.plot([-3,24],[y+.49,y+.49],lw=.8,color="#BFCFD8")
    label(-3,6.05,"Tile = seats out of three. Blue border = all seeds recovered a stable miss by substituting observed grips.",10,ink,False,"left")
    fig.text(.043,.092,"Pick uses pre-pickup inputs. Replay uses future observations for diagnosis. Any counts menus with a seated command.",fontsize=10,color=slate)
    fig.text(.043,.046,"* Fixed is the best constant within each row. The whole-panel benchmark uses one command across all six rows. Ranges show seed variation.",fontsize=9.6,color=slate)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=140)
    plt.close(fig)
    checked_save(REPORT/"panel.png",buf.getvalue())


if __name__=="__main__":
    main()
