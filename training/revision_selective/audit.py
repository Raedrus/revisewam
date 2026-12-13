"""Second calculation from terminal checks and issued order statistics."""
from collections import defaultdict
import numpy as np
from .protocol import (ROOT,OUT,CAL,RUN,REPORT,EXPERTS,COMMANDS,CORE,REGIMES,FIXED,ARMS,
                       checked,read,verify,require,digest)
from .sensors import store
from .results import rows


def exclusive(cases):
    out={}
    for k in EXPERTS:
        best=[x for x in cases if x[k].sum()>max(x[l].sum() for l in EXPERTS if k!=l)]
        out[k]=dict(available=sorted(set(x["draw"] for x in best)),
                    taken=sorted(set(x["draw"] for x in best if x["source"]==k)))
    return out


def gates(cases):
    cohort=[x for x in cases if x["regime"]!="IO_10"]
    def outcome(k):
        return np.stack([x[k] for x in cohort])
    main=outcome("selector")
    old=outcome("v3")
    net=(main-old).sum(axis=1).reshape(8,6).sum(axis=1)
    fixed=max(outcome(k).sum() for k in FIXED)
    utility=bool(net.sum()>=8 and np.sum(net>0)>=5 and main.sum()>fixed)
    protect=np.array([x["regime"] in ("IO_free","OI_free","IO_close","IO_4") for x in cohort])
    lost=int((old[protect]>main[protect]).sum())
    expose=(old[protect]>outcome("matched_knn")[protect])
    saved=int(np.count_nonzero(expose & (main[protect]==1)))
    benefits={}
    transfer=True
    for name,i,j in (("IO_16",2,1),("OI_16",1,0)):
        panel=[x for x in cohort if x["regime"]==name]
        benefits[name]=[x["draw"] for x in panel if x["a"]==i and x["b"]==j and
                        x["selector"].sum()>x["v3"].sum()]
        if len(benefits[name])<2 or sum(x["selector"].sum()-x["v3"].sum() for x in panel)<=0:
            transfer=False
    simpler=bool(main.sum()>max(outcome(k).sum() for k in ("support_G","support_retrieval")))
    captures=exclusive(cohort)
    flags=dict(utility=utility,preservation=lost==0,avoided_loss=saved>0,transfer=transfer,
        useful=utility and not lost and saved>0 and transfer,
        beats_unconditional=bool(main.sum()>max(outcome(k).sum() for k in ("matched_knn","primary"))),
        beats_support=simpler,three_way=simpler and min(len(v["taken"]) for v in captures.values())>=2)
    return dict(net=net.tolist(),gates=flags,beneficial=benefits,protected_losses=lost,
                exposed=int(expose.sum()),saved=saved,exclusive=captures,full_exclusive=exclusive(cases))


def main():
    m=checked()
    for k in ("evaluated","measurements"):
        verify(ROOT,read(OUT/f"{k}.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    issue=read(OUT/"decisions.json")
    require(issue["lock"]==digest(RUN/"lock.json"),"Parent identity")
    replay=read(OUT/"substitutions.json")
    summary=read(REPORT/"summary.json")
    attempts={x["trial"]:x for x in rows("attempts")}
    allrows={(x["seed"],x["scene"],int(x["rep"]),x["arm"]):x for x in rows("menus")}
    require(len(attempts)==504 and len(allrows)==9072,"Population")
    cases=defaultdict(list)
    for j in m["scenes"]:
        sid=j["scene_id"]
        result=np.full((3,3),-1,int)
        for job in j["jobs"]:
            tid=job["trial"]
            raw=read(OUT/"audit/trials"/tid/"ground-truth.json")["verdict"]
            success=all(raw["checks"].values())
            require(success==raw["success"]==bool(int(attempts[tid]["seated"])),"Grade drift")
            result[job["rep"],COMMANDS.index(job["command"])]=int(success)
        require(result.min()>=0,"Incomplete menu")
        issue_row=issue["scenes"][sid]
        for s in ("0","1","2"):
            router=issue_row["routing"]
            loc=router["seeds"][s]
            best=EXPERTS[int(np.argmin(loc["loss"]))]
            source=best if router["accepted"] else "v3"
            require(loc["routes"]==dict(selector=source,
                support_retrieval="matched_knn" if router["accepted"] else "v3",
                support_G="primary" if router["accepted"] else "v3",
                local_only=best,support_reuse="reuse_forecast" if router["accepted"] else "v3"),"Policy drift")
            record=dict(draw=j["block"]+1,regime=j["regime"],source=source,possible=result.max(1))
            arms=issue_row["arms"][s]
            positions={}
            for k in (*ARMS,"observed"):
                hits=[]
                for r in range(3):
                    x=allrows[s,sid,r,k]
                    obs=replay[sid][r]
                    if k=="observed" and obs is None:
                        require(not x["hit"] and not x["choice"],"Imputed hand")
                        hits.append(-1)
                        continue
                    arm=obs[s] if k=="observed" else arms[loc["routes"].get(k,k)]
                    if k in FIXED:
                        pos=COMMANDS.index(FIXED[k])
                    else:
                        score=np.asarray(arm["transport"])/(1+np.exp(-np.asarray(arm["logits"])))
                        require(np.allclose(arm["weighted"],score,atol=2e-7,rtol=1e-7)
                                and arm["transport"]==arms["v3"]["transport"],"Inconsistent scoring")
                        pos=int(np.argmax(arm["weighted"]))
                    positions[k]=pos
                    hits.append(result[r,pos])
                    require(int(x["hit"])==hits[-1] and int(x["choice"])==COMMANDS[pos] and
                        int(x["regret"])==result[r].max()-hits[-1],"Action mismatch")
                record[k]=np.array(hits)
            record.update(a=positions["v3"],b=positions["selector"])
            cases[s].append(record)
    for seed in summary["seeds"]:
        d=gates(cases[str(seed["seed"])])
        for k,val in d.items():
            require(seed[k]==val,"Independent result mismatch "+k)
    require(summary["gates"]=={k:all(s["gates"][k] for s in summary["seeds"]) for k in summary["gates"]},"Gates")
    totals=rows("totals")
    require(len(totals)==486,"Totals population")
    for x in totals:
        group=[v for v in cases[x["seed"]] if x["regime"] in ("all",v["regime"]) or
               (x["regime"]=="matched" and v["regime"]!="IO_10")]
        values=lambda k:np.concatenate([i[k] for i in group])
        pred=values(x["arm"])
        valid=pred>=0
        diff=(pred-values("v3"))[valid]
        require(np.array_equal([int(x[k]) for k in ("available","hits","gains","losses","possible")],
            [valid.sum(),pred[valid].sum(),(diff>0).sum(),(diff<0).sum(),values("possible")[valid].sum()]),
            "Aggregate mismatch")
    out=dict(terminal_checks=len(attempts),records=len(allrows),groups=len(totals),exact=True,gates=summary["gates"])
    store(REPORT/"independent.json",out)
    print(out)


if __name__=="__main__":
    main()
