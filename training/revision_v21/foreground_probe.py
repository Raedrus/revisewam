"""Fit-only optical falsification. No model fitting and no test-panel rescoring."""
from collections import Counter
import cv2
import numpy as np
from training.revision_v2.contracts import check,load,digest
from .contracts import REPORT,HERE,once
from .handoff_fit import ROLES,STORE,refs,packets,RESULT
from .handoff import evidence
from .foreground import crop_pair,component


def fit_only(role):
    check(role=="handoff_fit"==ROLES[0],"Fit-only diagnostic")
    check(load(RESULT)["passed"] is False,"Requires a closed unsuccessful study")
    return refs(role)


def segment(img):
    mask,valid=evidence(img)
    loc=np.nonzero(mask)[0]
    return bool(len(loc) and (loc.min()+176<333 or loc.max()>=702)),mask


def run():
    cv2.setNumThreads(1)
    data=fit_only("handoff_fit")
    records=[]
    illustrations={}
    for i,r in enumerate(data):
        (wr,ws),(part,side),_=crop_pair(*packets(r))
        old,mask=segment(wr)
        foreign=(mask>0)&(part.mask==0)
        removed=wr.copy()
        removed[foreign]=120
        new_bit,_=segment(removed)
        partial=wr.copy()
        partial[254:]=0
        row=dict(slot=r["id"],seal=r["seal"],optical=r["reason"],old_clip=old,filtered_clip=new_bit,
          wrist=part.state,workspace=side.state,primary_area=part.area,secondary_area=part.distractors,
          edge_foreign=int(foreign[702:].sum()),edge_main=int(np.count_nonzero(part.mask[702:])),
          partial_accepted=component(partial).clear)
        records.append(row)
        label=("Disconnected edge" if old and not new_bit else
               "Housing clips tab" if part.state=="housing" else
               "Visible outline" if part.clear and r["pose"] else "Unresolved")
        if label not in illustrations:
            z=wr.copy()
            for region,color in ((part.mask,(38,211,149)),(np.uint8(foreign)*255,(254,44,84))):
                c,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(z,c,-1,color,4)
            cv2.line(z,(0,157),(703,157),(34,137,238),3)
            tile=np.full((500,412,3),(17,26,40),np.uint8)
            tile[60:460,6:406]=cv2.resize(z,(400,400),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,label,(12,38),cv2.FONT_HERSHEY_DUPLEX,.80,(240,245,249),1,cv2.LINE_AA)
            cv2.putText(tile,f'Train {i+1:02d}    Original clip {int(old)}    Masked {int(new_bit)}',
                        (12,486),cv2.FONT_HERSHEY_SIMPLEX,.55,(219,226,237),1,cv2.LINE_AA)
            illustrations[label]=tile
    def counts(items):
        return dict(n=len(items),initial_flagged=sum(r["old_clip"] for r in items),
           filtered_flagged=sum(r["filtered_clip"] for r in items),
           disconnected_only=sum(r["old_clip"] and not r["filtered_clip"] for r in items),
           wrist=dict(Counter(r["wrist"] for r in items)),workspace=dict(Counter(r["workspace"] for r in items)),
           both_clear=sum(r["wrist"]==r["workspace"]=="clear" for r in items),
           partial_clear=sum(r["partial_accepted"] for r in items))
    parts={k:counts([r for r in records if r["optical"]==k]) for k in sorted({r["optical"] for r in records})}
    labels=["Visible outline","Disconnected edge","Housing clips tab"]
    img=np.hstack([illustrations[k] for k in labels])
    path=REPORT/"handoff-edges.png"
    once(path,cv2.imencode(".png",img[:,:,::-1])[1].tobytes())
    once(REPORT/"handoff-edges.json",dict(source=digest(STORE/"handoff_fit"/"reference.json"),
          program=digest(HERE/"foreground_probe.py"),preprocessor=digest(HERE/"foreground.py"),
          image=digest(path),parts=parts,total=counts(records),rows=records,
          scope="Fit-only diagnostic. No held-out calls, no model fit, no revised qualification."))
    print(parts)


if __name__=="__main__":
    run()
