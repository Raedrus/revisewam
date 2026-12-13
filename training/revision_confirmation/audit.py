"""Independent terminal, decision and statistical readback, without the registered reducer."""
from collections import Counter
import csv
import numpy as np
from .protocol import (ROOT,OUT,REPORT,COMMANDS,REGIMES,ARMS,CANDIDATE as K,FIXED,
                       read,require,verify,checked)
from .sensors import store


def csv_rows(name):
    with (REPORT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def calculate(x,actions,ceiling):
    # draw, condition, repetition, seed. The regime axis is always canonical.
    old=x["v3"]
    model=x[K]
    look=x["matched_knn"]
    block=(model-old).sum(axis=(1,2))
    rates=block.sum(axis=1)/54.
    avg=float(np.sum(rates)/36)
    sem=float(np.sqrt(np.sum((rates-avg)**2)/(35*36)))
    radius=2.0301079282503425*sem
    metrics=[]
    for s in range(3):
        subset=lambda a:a[:,[0,1,2,5],:,s]
        before=subset(old)
        actual=subset(model)
        at_risk=before>subset(look)
        lost=int(np.count_nonzero(before>actual))
        saved=int(np.sum(at_risk & (actual==1)))
        helpful={}
        after=block[:,s]
        for i,a,b in ((3,32,12),(4,12,-12)):
            net=(model[:,i,:,s]-old[:,i,:,s]).sum(axis=1)
            ids=(actions["v3"][:,i,s]==a)&(actions[K][:,i,s]==b)&(net>0)
            helpful[REGIMES[i]]=dict(net=int(net.sum()),beneficial=(1+np.flatnonzero(ids)).tolist())
        best=int(max(x[k][:,:,:,s].sum() for k in FIXED))
        delta=model[:,:,:,s]-old[:,:,:,s]
        flags=dict(gain=int(after.sum())>=36,fixed=int(model[:,:,:,s].sum())>best,
             consistency=int((after>0).sum())>=23,retention=lost==0,restraint=saved>0,
             **{k:len(v["beneficial"])>=9 and v["net"]>0 for k,v in helpful.items()})
        metrics.append(dict(seed=s,candidate=int(model[:,:,:,s].sum()),v3=int(old[:,:,:,s].sum()),
            best_fixed=best,net=int(after.sum()),draw_net=after.tolist(),positive=int((after>0).sum()),
            gains=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),
            protected_wins=int(before.sum()),protected_losses=lost,protected_exposed=int(at_risk.sum()),
            protected_saved=saved,targets=helpful,flags=flags))
    flags={k:all(z["flags"][k] for z in metrics) for k in metrics[0]["flags"]}
    flags["positive_interval"]=avg-radius>0
    return metrics,flags,rates,[avg,sem,avg-radius,avg+radius]


def main():
    m=checked()
    verify(ROOT,read(OUT/"measurements.json"))
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    pred=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    summary=read(REPORT/"summary.json")
    attempts={x["trial"]:x for x in csv_rows("attempts")}
    events={(r["scene"],int(r["seed"]),int(r["rep"]),r["arm"]):r for r in csv_rows("menus")}
    methods=(*ARMS,"observed")
    require(len(events)==648*3*len(methods) and len(attempts)==1944,"Record count")
    hits={k:np.full((36,6,3,3),-1,int) for k in methods}
    acts={k:np.zeros((36,6,3),int) for k in ARMS}
    best=np.full((36,6,3),-1,int)
    for j in m["scenes"]:
        sid=j["scene_id"]
        d,i=j["block"],REGIMES.index(j["regime"])
        truth=np.full((3,3),-1,int)
        for task in j["jobs"]:
            t=task["trial"]
            verdict=read(OUT/"audit/trials"/t/"ground-truth.json")["verdict"]
            y=all(verdict["checks"].values())
            require(y==bool(int(attempts[t]["seated"]))==verdict["success"],"Verdict disagreement")
            truth[task["rep"],COMMANDS.index(task["command"])]=y
        require(truth.min()>=0,"Missing trial")
        best[d,i]=truth.max(axis=1)
        for s in range(3):
            arms=pred[sid]["arms"][str(s)]
            for k in methods:
                for r in range(3):
                    event=events[sid,s,r,k]
                    if k=="observed" and not swaps[sid][r]:
                        require(event["choice"]==event["hit"]=="","Imputed observation")
                        continue
                    arm=swaps[sid][r][str(s)] if k=="observed" else arms[k]
                    if k in FIXED:
                        pos=COMMANDS.index(FIXED[k])
                    else:
                        weighted=np.array(arm["transport"])/(1+np.exp(-np.array(arm["logits"])))
                        require(arm["transport"]==arms["v3"]["transport"] and
                                np.allclose(weighted,arm["weighted"],rtol=1e-7,atol=2e-7),"Score mismatch")
                        pos=int(np.argmax(arm["weighted"]))
                    if k!="observed":
                        acts[k][d,i,s]=COMMANDS[pos]
                    hits[k][d,i,r,s]=truth[r,pos]
                    require(COMMANDS[pos]==arm["choices"]["weighted"]==int(event["choice"]) and
                            truth[r,pos]==int(event["hit"]) and
                            best[d,i,r]-truth[r,pos]==int(event["regret"]),"Choice or regret")
    require(all(hits[k].min()>=0 for k in ARMS),"Missing pre-pickup outcome")
    metrics,flags,rates,bounds=calculate(hits,acts,best)
    p=summary["paired"]
    require(metrics==summary["seeds"] and flags==summary["gates"] and
            np.allclose(bounds,[p[k] for k in ("mean","se","lower","upper")],rtol=0,atol=1e-11) and
            np.array_equal(rates,p["draws"]) and all(flags.values())==summary["statistical_and_engineering_pass"],
            "Independent decision mismatch")
    totals=csv_rows("totals")
    require(len(totals)==3*7*len(methods),"Missing tables")
    for row in totals:
        s,k=int(row["seed"]),row["arm"]
        idx=slice(None) if row["regime"]=="all" else REGIMES.index(row["regime"])
        y=hits[k][:,idx,:,s]
        valid=y>=0
        diff=(y-hits["v3"][:,idx,:,s])[valid]
        require([int(row[name]) for name in ("available","hits","gains","losses","possible")]==
            [valid.sum(),y[valid].sum(),(diff>0).sum(),(diff<0).sum(),best[:,idx,:][valid].sum()],"Totals disagreement")
    audit=dict(exact=True,terminal_checks=len(attempts),event_checks=len(events),totals=len(totals),gates=flags,
               **{"pass":all(flags.values())})
    store(REPORT/"independent.json",audit)
    print(audit)


if __name__=="__main__":
    main()
