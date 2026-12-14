"""Diagnostic figures from camera files and audit tables. No generated scene imagery."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import cv2
import numpy as np
from training.revision_v2.contracts import OUT,REPORT,load
from training.revision_v2.replay import camera,unpack
from training.revision_v2.visual_judge import pair,masks
from training.revision_v2.sensors import nest_crop
from .fixture import calibrate
from .provenance import DEST

DARK="#132d40"
MUTED="#486477"
GREEN="#007769"
RED="#ac462a"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":DARK,"axes.titlecolor":DARK,
                     "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED})


def title(f,h,s):
    f.text(.04,.938,h,fontsize=19,weight="bold")
    f.text(.04,.889,s,fontsize=10.8,color=MUTED)


def show(a,r):
    a.imshow(r,interpolation='nearest')
    a.axis("off")


def save(f,name):
    f.savefig(DEST/(name+".png"),dpi=145,facecolor="white")
    plt.close(f)


def fixture():
    x=load(DEST/'fixture.json')
    pair=next(a for a in x['B_old_valid']['pairs'] if a['draw']==0 and a['goal']==[0,13])
    src,m,_=calibrate()
    f=plt.figure(figsize=(13.4,7.4))
    title(f,"Where the rack signal travels","Old B validation   /   draw 0   /   same nominal pickup   /   two actual reset images")
    inputs=[]
    warps=[]
    for i,slot in enumerate(pair["slots"]):
        rgb=camera(OUT/'slots'/slot/'start-workspace.png')
        warp=cv2.warpPerspective(rgb,m,(384,256))
        inp=nest_crop(rgb)
        warps.append(warp)
        inputs.append(inp)
        if i==0:
            ax=f.add_axes([.037,.315,.39,.5])
            show(ax,rgb)
            ax.add_patch(Polygon(src,closed=True,fill=False,lw=1.7,color="#00f6b9"))
            ax.add_patch(Rectangle((260,260),360,360,fill=False,lw=1.5,color="#f49b42"))
            ax.set_title("Workspace camera  ·  1280 × 960",fontsize=11,pad=9)
        ax=f.add_axes([.454,.518-i*.365,.226,.29])
        show(ax,warp)
        ax.set_title(("IO" if i==0 else "OI")+"  ·  rectified 384 × 256",fontsize=10.5)
        ax=f.add_axes([.691,.518-i*.365,.146,.29])
        show(ax,inp)
        ax.set_title("Model input 128²",fontsize=10.5)
    d=np.sqrt(np.mean(np.square(inputs[0].astype(float)-inputs[1]),axis=-1))
    ax=f.add_axes([.855,.518,.125,.29])
    ax.imshow(d,cmap='magma',interpolation='nearest',vmin=0,vmax=90)
    ax.set_title("RGB difference",fontsize=10.5)
    ax.axis("off")
    ax=f.add_axes([.855,.153,.125,.29])
    ax.imshow(d.reshape(8,16,8,16).mean((1,3)),cmap='magma',interpolation='nearest')
    ax.set_title("16 px cells",fontsize=10.5)
    ax.axis("off")
    f.text(.045,.25,"Green shows the nest crop. Orange shows the pickup crop.",fontsize=10,color=MUTED)
    f.text(.045,.185,"The guide shift spans 17–18 native pixels",fontsize=12.4,weight='bold')
    f.text(.045,.132,"and about 9 pixels in the network input.",fontsize=12.4,weight='bold')
    f.text(.045,.046,"Right column shows channel RMS difference and its 8 × 8 spatial average, each with its own contrast. These are image measurements, not attention maps.",fontsize=9.7,color=MUTED)
    save(f,"fixture")


def handoff(rows):
    cases=[]
    for g in (None,16,4):
        cases.append(next(r for r in rows if r['role']=='A_fit' and r['gap']==g and r['goal']==[32,13] and r.get('hand',{}).get('box')))
    cases.append(next(r for r in rows if r['role']=='judge_transfer' and r['status']=='sensor_fault' and r['goal'][0]==32))
    f=plt.figure(figsize=(13,6.6))
    title(f,"Why the handoff stops before placement","Arrival wrist RGB   /   same +32 mm request   /   fixed crop of the native sensor   /   first matching record per group")
    for i,(r,label) in enumerate(zip(cases,("A  ·  free","A  ·  flat, 16 mm","A  ·  flat, 4 mm","Transfer  ·  flat, 4 mm"))):
        img=camera(OUT/'slots'/r['slot']/'arrival-wrist.png')
        h=r['hand']
        x,y,w,t=h["box"]
        col=GREEN if h["decision"] else RED
        a=f.add_axes([.036+i*.24,.276,.214,.51])
        show(a,img[180:870,350:930])
        a.set_title(label,fontsize=11.5,pad=9)
        a.add_patch(Rectangle((x-350,y-180),w,t,fill=False,linewidth=1.6,color=col))
        a.plot([x+w/2-350]*2,[y-180,y+t-181],"o",ms=4,c=col)
        f.text(.143+i*.24,.218,f"{t} px   /   {h['inferred_mm']:.1f} mm",color=col,weight='bold',ha='center',fontsize=12)
        f.text(.143+i*.24,.167,"ACCEPTED" if h["decision"] else "OUTSIDE DEPTH RANGE",ha='center',fontsize=9.5,color=col)
    f.text(.043,.085,"Boxes enclose the largest orange contour. Dots show the two image endpoints used to fit a horizontal 90 mm tab.",fontsize=10.5)
    f.text(.043,.039,"The millimetres are inferred offsets from the fingertip. Values outside [−20, +10] mm are rejected. These values do not measure actual tab depth.",fontsize=10,color=MUTED)
    save(f,"handoff")


def feedback(rows,grades):
    old=next(r for r in rows if r["role"]=="judge_valid" and r["visual"]=="s")
    ids=[r['slot'] for r in load(REPORT/"judge-transfer.json")['rows']]
    by={r['slot']:r for r in rows}
    f=plt.figure(figsize=(14.3,6.6))
    title(f,"What the feedback judge actually sees","One old positive and all five reviewable transfer attempts, in blind-review order. Each column shows the exact two fields used for masking.")
    for i,r in enumerate([old]+[by[j] for j in ids]):
        left=.034+.159*i
        near,top=pair(OUT/'slots'/r['slot'])
        a=f.add_axes([left,.59,.147,.195])
        show(a,near[395:625,445:837])
        a.set_title(("Old validation" if i==0 else "Transfer "+str(i))+"  ·  "+r['layout'],fontsize=10.8,pad=10)
        a=f.add_axes([left,.32,.147,.248])
        show(a,top[212:507,718:1034])
        x=left+.0735
        p=grades[r['slot']]
        grade={"s":"seat","m":"miss","u":"unknown"}
        f.text(x,.259,"Blind  "+grade[r['blind']],ha="center",fontsize=10,color=MUTED)
        f.text(x,.203,f"Auto  {grade[r['visual']]}  {r['distance']:.3f}",ha="center",fontsize=10.5,weight='bold')
        f.text(x,.14,"Physical pass" if p['success'] else "Physical miss",ha="center",fontsize=11,weight='bold',color=GREEN if p['success'] else RED)
        if r["visual"]=="u":
            f.text(x,.09,f"Height spread {p['bottom_height_spread_mm']:.2f} mm",ha="center",fontsize=9,color=RED)
    f.text(.035,.023,"RGB distance ≤0.15 earns a seat and ≥0.45 a miss. Physical grades are shown only for the independent audit. The three abstentions exceed the 1.5 mm height-spread limit.",fontsize=9.7,color=MUTED)
    save(f,"judge")


def jaws(rows):
    f=plt.figure(figsize=(12.4,5.8))
    title(f,"A visible seat can coincide with a closed gripper","Qualification   /   all 13 positive image calls   /   measured total finger gap from the first confirmed opening")
    a=f.add_axes([.085,.20,.868,.592])
    for r in rows:
        if r["role"]!="actor_qualify" or not r["original"]:
            continue
        m=unpack(OUT/'slots'/r['slot']/'motion.npz')
        gap=m['q'][r['first_open']:,7:].sum(1)*1000
        x=np.arange(len(gap))/30
        col=GREEN if r['later'] else RED
        a.plot(x,gap,color=col,alpha=.5 if r['later'] else .95,lw=1.4 if r['later'] else 2.1)
        a.scatter(x[-1],gap[-1],s=22,c=col)
    a.axhline(45,color=MUTED,ls='--',lw=1.2)
    a.set_ylim(-2,86)
    a.set_ylabel("Total gap (mm)")
    a.set_xlabel("Seconds since measured opening")
    a.spines[['top','right']].set_visible(False)
    a.text(.97,.585,"45 mm threshold",ha="right",transform=a.transAxes,color=MUTED,fontsize=10)
    f.text(.085,.045,"10 cleared at the end",color=GREEN,fontsize=11.5,weight='bold')
    f.text(.36,.045,"3 reclosed after opening, all OI at −12 mm",color=RED,fontsize=11.5,weight='bold')
    save(f,"jaws")


if __name__=="__main__":
    rows=load(DEST/'sensor.json')['rows']
    fixture()
    handoff(rows)
    feedback(rows,load(DEST/'scoring-only.json'))
    jaws(rows)

