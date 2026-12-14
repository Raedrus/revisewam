"""Measure selection headroom without fitting or choosing a policy."""
from collections import Counter,defaultdict
from itertools import combinations
import random
import sys
import cv2
import numpy as np
from training.revision_v2.contracts import check,digest,load,verify
from training.revision_v2.matching import compatible
from training.revision_v2.replay import camera,unpack
from training.revision_v2.handoff import arrival
from .contracts import HERE,REPORT,OUT,once
from .contrast_collect import PLAN,LEDGER,BLIND,ROLE
from .screen import check_motor
from .roles import config
from .journal import consumed,verify_authority
from .instrument import read
from .events import reduce_events
from .review_labels import make_panels,annotate,inputs

READY=BLIND/"anonymous.json"
RESULT=REPORT/"contrast-sensor.json"


def read_pair(tok):
    return inputs(tok,OUT/"slots"/tok["id"])


def blind(key):
    ctx=verify_authority(ROLE,key)
    eligible=[]
    rows=load(LEDGER)["rows"]
    check(len(rows)==ctx["n"] and not (BLIND/"primary.json").exists(),"Invalid enrollment")
    for r in rows:
        f=OUT/"slots"/r["slot"]
        check(consumed(f,r,key),"No incomplete study")
        if load(f/"outcome.json")["status"]=="withdrawn":
            eligible.append(dict(id=r["slot"],seal=digest(f/"seal.json")))
    random.Random(214997).shuffle(eligible)
    once(READY,dict(items=eligible,authority=key))
    make_panels(eligible,BLIND,read_pair)
    print("Prepared blinded observations",len(eligible))


def verify_match(row,q):
    f=OUT/"slots"/row["slot"]
    common=OUT/"matched"/row["match"]
    verify(common,load(common/"seal.json"))
    original=load(f/"match.json")
    check(original["reference"]==digest(common/"seal.json"),"Detached match")
    def pair(path,prefix):
        return [camera(path/(prefix+k+".png")) for k in ("workspace","wrist")]
    raw,shared=pair(f,"fresh-"),pair(common,"")
    test=compatible(raw,shared,q,unpack(common/"joints.npz")["q"],config()["matching"])
    check(all(test[k]==original[k] for k in test),"Replaced match")
    chosen=shared if test["eligible"] else raw
    check(all(np.array_equal(a,b) for a,b in zip(chosen,pair(f,"start-"))),"Altered reset")
    return test["eligible"]


def measure(r,answer,key,bundle):
    f=OUT/"slots"/r["slot"]
    m,info,cmd,crops=read(r,key)
    check(info["actor"]==bundle and info["arm"]=="P1" and not info["engineered_control"],
          "Wrong policy")
    if "arrival" in info["boundaries"]:
        at=info["boundaries"]["arrival"]
        check(info["arrived"]==arrival(camera(f/"arrival-wrist.png"),m["q"][at]),"Entry mismatch")
    log=check_motor(f,m,info,cmd,crops,"P1")
    seal=digest(f/"seal.json")
    check((answer is not None)==(info["status"]=="withdrawn") and (answer is None or
          answer["seal"]==seal),"Unpaired optical label")
    ev=reduce_events(m,info,answer["consensus"] if answer is not None else "u")
    return dict(**{k:r[k] for k in ("slot","match","group","replicate","layout","mode","goal","draw")},
                seal=seal,matched=verify_match(r,m["q"][0]),status=info["status"],commands=len(log),
                **{k:getattr(ev,k).value for k in "LCADOHWSY"})


def summarize(rows):
    n=len(rows)
    return dict(n=n,unmatched=sum(not r["matched"] for r in rows),
          status=dict(Counter(r["status"] for r in rows)),unknown=sum(r["Y"] is None for r in rows),
          clear_misses=sum(r["S"] is False and r["W"] is True for r in rows),
          **{k:sum(r[k] is True for r in rows) for k in "LCADOHWSY"})


def contrast(rows,cfg):
    """A matched repeat is its own menu. Require the same winning alternative twice."""
    goals=[r[0] for r in cfg["menu"]]
    check(len(rows)==cfg["attempts"] and len(set(goals))==len(goals),"Wrong denominator")
    grouped=defaultdict(dict)
    for r in rows:
        key=(r["group"],r["mode"],r["layout"],r["replicate"])
        x=r["goal"][0]
        check(x not in grouped[key] and r["goal"] in cfg["menu"],"Duplicate or foreign intent")
        grouped[key][x]=r
    parents=sorted({r["group"] for r in rows})
    check(len(parents)==cfg["draws"] and len({r["slot"] for r in rows})==len(rows),"Repeated slot")
    menus=[]
    records=[]
    for mode,_ in cfg["setups"]:
        for g in parents:
            values={}
            for layout in cfg["layouts"]:
                block=[]
                for rep in range(cfg["repeats"]):
                    menu=grouped[g,mode,layout,rep]
                    check(set(menu)==set(goals) and len({r["match"] for r in menu.values()})==1,
                          "Missing candidates")
                    y={x:menu[x]["Y"] for x in goals}
                    matched=all(menu[x]["matched"] for x in goals)
                    winners=[x for x in goals if y[x] is True]
                    rescue=winners if matched and y[0] is False else []
                    menus.append(dict(group=g,mode=mode,layout=layout,replicate=rep,matched=matched,
                          known=all(v is not None for v in y.values()),center=y[0],winners=winners,rescues=rescue))
                    block.append((matched,y))
                values[layout]=block
                def repeat(x,truth):
                    return all(ok and y[x] is truth for ok,y in block)
                stable=[x for x in goals if x and repeat(0,False) and repeat(x,True)]
                disagree=[x for x in goals if all(ok and y[x] is not None for ok,y in block)
                          and len({y[x] for _,y in block})>1]
                records.append(dict(group=g,mode=mode,layout=layout,repeated_rescue=stable,
                            discordant_intents=disagree))
            def wins(layout,a,b):
                return all(ok and y[a] is True and y[b] is False for ok,y in values[layout])
            flips=[[a,b] for a in goals for b in goals if a!=b and wins("IO",a,b) and wins("OI",b,a)]
            for rec in records[-2:]:
                rec["repeated_io_oi"]=flips
    families={}
    for mode,_ in cfg["setups"]:
        for layout in cfg["layouts"]:
            def subset(seq):
                return [r for r in seq if r["layout"]==layout and r["mode"]==mode]
            group,sub,units=subset(rows),subset(menus),subset(records)
            rescues={str(x):sum(x in r["repeated_rescue"] for r in units) for x in goals if x}
            yes={r["group"] for r in group if r["S"] is True and r["matched"]}
            no={r["group"] for r in group if r["S"] is False and r["matched"]}
            families[mode+"-"+layout]=dict(**summarize(group),by_offset={str(x):summarize(
                [r for r in group if r["goal"][0]==x]) for x in goals},menus=len(sub),
                complete=sum(r["matched"] and r["known"] for r in sub),
                centered=sum(r["center"] is True for r in sub),any_win=sum(bool(r["winners"]) for r in sub),
                rescues=sum(bool(r["rescues"]) for r in sub),recurring=rescues,
                headroom=max(rescues.values())>=2,parents_with_both=len(yes&no),
                geometry=len(yes&no)>=2)
    return dict(families=families,menus=menus,repeats=records)


def close(votes):
    d=load(READY)
    ctx=verify_authority(ROLE,d["authority"])
    annotate(d["items"],BLIND,votes,read_pair)
    refs=load(BLIND/"consensus.json")
    labels={r["id"]:r for r in refs["rows"]}
    check(set(labels)=={r["id"] for r in d["items"]},"Changed reference set")
    rows=[measure(r,labels.get(r["slot"]),d["authority"],ctx["bundle"]) for r in load(LEDGER)["rows"]]
    summary=contrast(rows,load(PLAN))
    once(RESULT,dict(authority=d["authority"],proof=digest(BLIND/"consensus.json"),rows=rows,
         reference=digest(READY),summary=summarize(rows),**summary))
    print(summarize(rows))


if __name__=="__main__":
    cv2.setNumThreads(1)
    check(len(sys.argv)==2,"Supply the sealed blind reading")
    close(sys.argv[1])
