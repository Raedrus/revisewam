"""Reverse-order dispatch equivalence. No model-selected skill or task score."""
import time
from tempfile import TemporaryDirectory
from pathlib import Path
from hashlib import sha256
import numpy as np
from training.revision_v2.contracts import check,load,digest,SKILLS
from .contracts import HERE,OUT,REPORT,once
from .route_actor import START,SWITCH,CONTINUE,RoutedActor
from .roles import schedule,ROLES
from .instrument import read,packets
from .executor import LOG,guarded


def probe(row,worker,authority):
    f=OUT/"slots"/row["slot"]
    record=read(row,authority)
    issued=record[0]["targets"]
    invocations=[[] for _ in range(3)]
    original=np.fromfile(f/"motor.bin",dtype=LOG)
    for p,x,applied in packets(f,*record):
        invocations[p.stage].append((p,x,applied))
    results=[]
    # Start fresh even for nonzero clocks, with only the current handoff packet.
    for j in (2,1,0):
        sequence=invocations[j]
        if not sequence:
            continue
        count=0
        trace=sha256()
        latencies=[]
        for i,(p,x,applied) in enumerate(sequence):
            start=time.monotonic_ns()
            raw,key=worker.predict(p,x,CONTINUE if i else START)
            latencies.append((time.monotonic_ns()-start)*1e-6)
            trace.update(bytes.fromhex(key)+raw.tobytes())
            y=original[p.tick]
            length=280 if j==2 else 152
            check(np.array_equal(raw[:length],y["raw"][:length]) and raw[-1]==y["raw"][-1],
                  f"Different actor output at {j} tick {p.tick}")
            u,code,reason,count,override=guarded(p.q[-1],raw,p.stage,"P1",count)
            check(not override and np.array_equal(u,y["target"]) and y["reason"]==reason and
                  (not applied or np.array_equal(u,issued[p.tick])),"Guard divergence")
        results.append(dict(stage=j,entry_tick=sequence[0][0].tick,n=len(sequence),motor_sha256=trace.hexdigest(),
                   latency_ms=np.quantile(latencies,[.5,.95,.99]).tolist()))
    check(sum(r["n"] for r in results)==len(original),"Dropped decisions")
    return dict(slot=row["slot"],seal=digest(f/"seal.json"),records=results)


def run():
    screen=load(REPORT/"place-screen.json")
    authority=screen["authority"]
    check(screen["decision"]["candidate"]=="P1","Wrong policy")
    rows=[r for r in schedule(ROLES[1]) if r["arm"]=="P1"]
    results=[]
    with TemporaryDirectory(prefix="rw21-order-") as tmp:
        worker=RoutedActor(Path(tmp))
        try:
            for row in rows:
                result=probe(row,worker,authority)
                results.append(result)
                print("REVERSED",len(results),row["slot"],flush=True)
        finally:
            worker.close()
    totals={}
    for j,skill in enumerate(SKILLS):
        xs=[x for r in results for x in r["records"] if x["stage"]==j]
        totals[skill]=dict(starts=len(xs),commands=sum(r["n"] for r in xs))
    sources={name:digest(HERE/name) for name in ("route_replay.py","invocation.py","route_actor.py")}
    once(REPORT/"invocation-replay.json",dict(identity=worker.identity,code=sources,
            source=digest(REPORT/"place-screen.json"),rows=results,totals=totals,
            scope="Stage-ordered sensor replay reversed. No task or autonomous skill-choice credit."))
    print(totals)


if __name__=="__main__":
    run()
