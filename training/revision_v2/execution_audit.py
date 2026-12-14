"""Re-evaluate the final decision stream from archived sensor packets in a bare package."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .contracts import OUT,REPORT,load,digest,check,SKILLS
from .cohorts import receipt,locked,audit_registration
from .choice import issued,NAME
from .dataset import RECORD
from .shadow import shadow
from .isolation import isolated_broker,assemble
from .start_audit import start_only
from .sensors import pickup_frame
from .replay import unpack
from .planning_worker import packet


def latency(ns):
    ms=np.array(ns,dtype=np.float64)*1.e-6
    check(len(ms) and (ms>0).all(),"Missing durations")
    return dict(n=len(ms),p50=float(np.median(ms)),p95=float(np.quantile(ms,.95)),
             max=float(ms.max()),over_tick=int((ms>1000/30).sum()),seconds=float(ms.sum()/1000))


def run():
    schedule=locked(NAME)
    closed=load(REPORT/"choice.json")
    check(len(closed["rows"])==len(schedule["rows"])==48,"Open physical trial")
    source=OUT/"actors"/schedule["description"]["model"]
    timings={j:[] for j in range(3)}
    attempts=[]
    plans={}
    with TemporaryDirectory(prefix="selection-control-") as temp:
        root=Path(temp)
        broker=isolated_broker(root)(assemble(root,source))
        check(broker.identity==schedule["description"]["actor"],"Policy mismatch")
        try:
            for row in schedule["rows"]:
                f=audit_registration(NAME,row)
                record=load(f/"outcome.json")
                req=load(f/"command.json")
                p=issued(row)
                plan=load(p)
                initial=start_only(f)
                check(record["decision"]==digest(p) and plan["issued"]<record["finished"],
                      "Decision lineage")
                check(record["shared"]==(digest(packet(initial))==plan["observation"]),"Start receipt")
                xyz,axis=pickup_frame(initial.workspace,initial.wrist,initial.measured[-1])
                check(np.array_equal(xyz,req["local"]["tab_xyz"]) and
                    np.array_equal(axis,req["local"]["tab_axis"]),"Calibration replay")
                calls=shadow(broker,row,actual=True)
                motion=unpack(f/"motion.npz")
                raw=np.fromfile(f/"policy.bin",dtype=RECORD)
                stage=motion["stage"][motion["stage"]<3]
                check(len(stage)==sum(c[0] for c in calls),"Stage count")
                check(len(raw)==len(stage)+int(record["status"].startswith("abort_")),
                      "Non-dispatched decision")
                for j in timings:
                    timings[j].extend(raw["ns"][:len(stage)][stage==j].tolist())
                attempts.append(dict(slot=row["slot"],seal=digest(f/"seal.json"),
                    controls=len(stage),hold=int((motion["stage"]==3).sum()),
                    nondispatched=len(raw)-len(stage),stages=calls,decision=record["decision"]))
                plans[record["decision"]]=dict(request=plan["request_ns"],model=plan["inference_ns"])
                if len(attempts)%8==0:
                    print("Replayed",len(attempts),flush=True)
        finally:
            broker.close()
    check(len(plans)==16,"Planner count")
    result=dict(choice=digest(REPORT/"choice.json"),actor=schedule["description"]["actor"],
          observations="recomputed reset pose from RGB, then exact policy packets on observed sensor sequence",
          attempted=len(attempts),replayed=sum(r["controls"] for r in attempts),
          holds=sum(r["hold"] for r in attempts),nondispatched=sum(r["nondispatched"] for r in attempts),
          actor_ms={SKILLS[j]:latency(x) for j,x in timings.items()},
          policy_ms=latency(sum(timings.values(),[])),plans=plans,
          broker_ms=latency([q["request"] for q in plans.values()]),
          model_ms=latency([q["model"] for q in plans.values()]),attempts=attempts)
    receipt(REPORT/"execution-replay.json",result)
    print(result["replayed"],result["policy_ms"],result["broker_ms"])


if __name__=="__main__":
    run()
