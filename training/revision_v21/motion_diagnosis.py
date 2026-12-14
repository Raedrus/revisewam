"""Post-decision breakdown using issued and measured responses, never outcome labels."""
from collections import defaultdict
import numpy as np
from training.revision_v2.contracts import check,digest,load,SKILLS
from training.revision_v2.replay import unpack
from .contracts import HERE,REPORT,OUT,once
from .executor import LOG,ARM_CLAMP,JAW_CLAMP,ABORT,LIMIT


def motor(row):
    f=OUT/"slots"/row["slot"]
    check(digest(f/"seal.json")==row["seal"],"Replaced trial")
    seal=load(f/"seal.json")
    check(all(digest(f/name)==seal[name] for name in ("motor.bin","motion.npz")),"Motion mismatch")
    m=unpack(f/"motion.npz")
    log=np.fromfile(f/"motor.bin",dtype=LOG)
    issued=(log["reason"]&(ABORT|LIMIT))==0
    check(np.array_equal(log["target"][issued],m["targets"][m["stage"]<3]),"Missing command")
    phases={}
    for j,key in enumerate(SKILLS):
        x=log[log["stage"]==j]
        phases[key]=dict(count=len(x),arm_clamp=int(np.count_nonzero(x["reason"]&ARM_CLAMP)),
                 jaw_clamp=int(np.count_nonzero(x["reason"]&JAW_CLAMP)),
                 override_steps=int(np.count_nonzero(x["override"])),
                 override_changed=int(np.count_nonzero((x["override"]==1)&(x["raw"][:,7]<.0225))),
                 veto=int(np.count_nonzero(x["reason"]&(ABORT|LIMIT))))
    result=dict(slot=row["slot"],arm=row["arm"],match=row["match"],phases=phases,
             all_latency_ms=np.quantile(log["ns"]/1e6,[.5,.95,.99]).tolist())
    if row["O"] is True:
        t=row["reasons"]["O"]["tick"]
        late=log[(log["stage"]==2)&(np.arange(len(log))>=t)]
        probes=late["raw"][:,7].astype(float)*2000
        result.update(reclose_proposal=bool((probes<45).any()),
            minimum_open_target_mm=float(np.min(probes)) if len(probes) else None,
            gap_final_mm=float(m["q"][-1,7:].sum()*1000),
            placement_ticks_to_open=int(t-row["reasons"]["place_entry"]))
    return result


def main():
    src=REPORT/"place-screen.json"
    check(load(REPORT/"screen-readback.json")["original"]==digest(src),"No verified decision")
    data=load(src)
    readings=[motor(r) for r in data["rows"]]
    outcomes={}
    for arm in ("P0","P1","P2","P3","P4","P5"):
        trials=[r for r in readings if r["arm"]==arm]
        phases={k:{s:sum(r["phases"][k][s] for r in trials) for s in trials[0]["phases"][k]} for k in SKILLS}
        eligible=[r for r in trials if "reclose_proposal" in r]
        times=[r["placement_ticks_to_open"] for r in eligible]
        outcomes[arm]=dict(arms=phases,confirmed=len(eligible),
                 reclose_proposed=sum(r["reclose_proposal"] for r in eligible),
                 open_ticks=np.quantile(times,[0,.5,1]).tolist() if times else [])
        print(arm,phases["place"],outcomes[arm]["reclose_proposed"],outcomes[arm]["open_ticks"])
    once(REPORT/"motion-diagnosis.json",dict(scope="Post-decision diagnostic. Reclosure proposal counts a raw jaw command below 45 mm after confirmation, including veto rows.",
            original=digest(src),code=digest(HERE/"motion_diagnosis.py"),summary=outcomes,rows=readings))


if __name__=="__main__":
    main()
