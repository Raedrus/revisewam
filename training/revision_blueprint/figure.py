"""Per-condition repeat history and separate archive/placement qualifications."""
from io import BytesIO
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from training.revision_discovery.data import checked_save
from .repeat import REPORT, read


def draw():
    r = read(REPORT/"summary.json")
    ink,muted = "#132f48","#4a6073"
    colors = {12:"#087460",32:"#315da2",None:"#e7edf2"}
    fig = plt.figure(figsize=(12,6.1),facecolor="white")
    ax = fig.add_axes((0,0,1,1))
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.axis("off")
    def text(x,y,s,size=10,color=ink,weight="normal",align="left"):
        ax.text(x,y,s,va="center",ha=align,color=color,fontsize=size,weight=weight)
    def cell(x,y,value):
        ax.add_patch(FancyBboxPatch((x-.044,y-.026),.088,.052,boxstyle="round,pad=0,rounding_size=.005",
                                    facecolor=colors[value],edgecolor="none"))
        text(x,y,"None" if value is None else f"+{value}",10,muted if value is None else "white","bold","center")
    text(.04,.925,"Only two starting conditions kept the same winning grasp",19,ink,"bold")
    text(.04,.859,"Eleven selected starts   /   Two new simulator sessions per condition   /   Three commands per session",11,muted)
    for x,title in zip((.08,.17,.27,.37),("Reset","Original","Repeat 1","Repeat 2")):
        text(x,.765,title,10,ink,"bold","center")
    for i,b in enumerate(r["gate"]["blocks"]):
        y=.703-.059*i
        text(.08,y,str(b["source"]),10,muted,align="center")
        cell(.17,y,b["original"])
        for x,w in zip((.27,.37),b["repeats"]):
            assert len(w)<=1
            cell(x,y,w[0] if w else None)
    ax.plot([.45,.45],[.076,.79],lw=1,color="#dae3eb")
    text(.49,.764,"Which extra hand details qualified?",13,ink,"bold")
    text(.49,.698,"Candidates",10,muted,"bold")
    text(.76,.698,"Forecast",10,muted,"bold","center")
    text(.89,.698,"Placement",10,muted,"bold","center")
    for j,name in enumerate(("wrist_1","finger_1","joint_1","wrist_2","finger_2","joint_2")):
        mode,width=name.split("_")
        title={"wrist":"Wrist","finger":"Fingers","joint":"Wrist + fingers"}[mode]
        y=.636-j*.063
        text(.49,y,f"{title}  ·  {width}D",11)
        for x,k in ((.76,"transfer"),(.89,"placement")):
            good=name in r["decision"][k]
            text(x,y,"Pass" if good else "Fail",10,colors[12] if good else muted,"bold","center")
    text(.49,.221,"No extra detail passed both tests.",13,ink,"bold")
    text(.49,.157,"The incumbent and all revised DINOv2 rankings chose +32.",10,muted)
    text(.49,.105,"That seated on 7 of 22 repeats. No grasp seated on 13.",10,muted)
    buf=BytesIO()
    fig.savefig(buf,format="png",dpi=140)
    plt.close(fig)
    checked_save(REPORT/"results.png",buf.getvalue())


if __name__=="__main__":
    draw()
