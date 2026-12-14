"""Check matched fixture visibility without fitting a classifier or using outcomes."""
from collections import defaultdict
from itertools import combinations
import numpy as np
import torch
from .contracts import check,REPORT,load,digest
from .effects import ARCHIVE
from .cohorts import receipt,locked
from .study import data_for
from .targets import downstream
from .fit import observed_code
from .compact import validate
from .bundle import load_core
from .plots import setup,plt,save,MUTED


def contrast(rows,features):
    """For each pair of different draws and the same pickup intent, cross both layouts."""
    a=features.cpu().double().flatten(1)
    ids={(r["goal"][0],r["draw"],r["layout"]):i for i,r in enumerate(rows)}
    draws=sorted({v[1] for v in ids})
    values={}
    for g in (-12,0,12,32):
        def rms(i,j,k,l):
            return float((a[ids[g,i,k]]-a[ids[g,j,l]]).square().mean().sqrt())
        for i,j in combinations(draws,2):
            same=.5*(rms(i,j,"IO","IO")+rms(i,j,"OI","OI"))
            diff=.5*(rms(i,j,"IO","OI")+rms(i,j,"OI","IO"))
            values[f"{g}/{i}-{j}"]=dict(within=same,across=diff)
    return dict(comparisons=len(values),larger=sum(a["across"]>a["within"] for a in values.values()),
        between=float(np.mean([a["across"] for a in values.values()])),
        within=float(np.mean([a["within"] for a in values.values()])),paired=values)


def draw(rows,data):
    setup()
    fig,axes=plt.subplots(2,5,figsize=(11.9,5.9))
    fig.subplots_adjust(left=.102,top=.711,bottom=.152,wspace=.12,hspace=.09,right=.969)
    fig.text(.038,.905,"Can the cameras see the difference between racks?",fontsize=18,weight="bold")
    fig.text(.038,.842,"Old B validation    /    Draw 0    /    Raw 128 × 128 model inputs",color=MUTED)
    for i,layout in enumerate(("IO","OI")):
        for j,g in enumerate((0,-12,0,12,32)):
            a=axes[i,j]
            a.axis("off")
            k=next(k for k,r in enumerate(rows) if r["draw"]==0 and r["layout"]==layout and r["goal"][0]==g)
            a.imshow(data[k]["nest" if j==0 else "arrival_hand"],interpolation="nearest")
            if not i:
                a.set_title("Start nest" if j==0 else f"Hand, {g:+d} mm" if g else "Hand, 0 mm",fontsize=11,pad=8)
            if j==0:
                a.text(-.29,.5,layout,transform=a.transAxes,va="center",ha="center",weight="bold",fontsize=14)
    fig.text(.038,.058,"The two narrow guides move between layouts. The hand crop changes strongly with pickup position. These images contain no terminal grades.",color=MUTED,fontsize=10)
    save(fig,"camera-inputs")


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    check((REPORT/"audit_only/choice-analysis.json").is_file(),"Close decisions first")
    samples=locked("archive")
    rows,data,sha=data_for(samples["rows"],"B_old_valid")
    tensors=downstream(data,"cpu")
    check(tensors["entered"].all(),"Incomplete paired design")
    results=dict(raw_nest=contrast(rows,tensors["nest"]),raw_hand=contrast(rows,tensors["hand"]))
    for s in load(ARCHIVE)["train"]["seeds"]:
        m,_,_=load_core(validate(s),"cpu")
        results[f"V{s}"]=contrast(rows,m["fixture"](tensors["nest"]))
        results[f"R{s}"]=contrast(rows,observed_code(m["reader"],tensors))
    receipt(REPORT/"audit_only/view-response.json",dict(source=sha,draws=4,diagnostic_only=True,
               controls=results,slots=[r["slot"] for r in rows]))
    draw(rows,data)
    for k,d in results.items():
        print(k,d["larger"],d["comparisons"],d["between"],d["within"])


if __name__=="__main__":
    run()
