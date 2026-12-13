"""Seal a 12-row reliability table before opening the independent test."""
import sys,io,time
import numpy as np
import torch
from training.fixture_b_zeroshot.common import load_local
from training.revision_adaptation.rank import load_locked,infer
from training.revision_adaptation.adapters import dino,fingerprint
from training.revision_adaptation.guard import no_files
from training.revision_stage2.predict import _arrival
from .boundary import sensor_packet,hand_packet,check_scores
from .sensors import substitute
from .calibrate import replay
from .protocol import (ROOT,RUN,OUT,CAL,FIT,HERE,EXPERTS,COMMANDS,read,verify,require,digest,
                       registered,write,hashes,publish)
from .routing import gallery,validate,distances


def provenance(m):
    from training.revision_qualification.geometry import verify_geometry
    verify(CAL,read(CAL/"issued.json"))
    require(not (CAL/"scoring").exists() and not (CAL/"audit/trials").exists(),"Scored calibration")
    logs=[read(p) for p in (CAL/"logs").glob("*.json")]
    require(len(logs)==24 and all(x["code"]==0 for x in logs),"Session population")
    require({p.name for p in (CAL/"trials").iterdir()}=={t["trial"] for j in m["scenes"] for t in j["jobs"]},"Trials")
    offset=load_local("probe_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    grasp=load_local("probe_grasp","outputs/mini-pilot-v2/breakaway.py").execute_breakaway
    counts=np.zeros(2,int)
    files=[CAL/"issued.json",*(CAL/"logs").glob("*")]
    for j in m["scenes"]:
        sid=j["scene_id"]
        start=CAL/"starts"/sid
        verify(start,read(start/"receipt.json"))
        log=next(x for x in logs if x["index"]==j["reset"] and x["phase"]=="execute")
        last=log["start"]
        require(last>(CAL/"issued.json").stat().st_mtime_ns,"Early calibration")
        for directory in ("interventions","audit/support"):
            f=CAL/directory/f"execute-{sid}.json"
            require(read(f)==read(CAL/directory/f"capture-{sid}.json"),"Geometry drift")
            files.append(f)
        verify_geometry(j,read(CAL/"interventions"/f"execute-{sid}.json"))
        for job in j["jobs"]:
            folder=CAL/"trials"/job["trial"]
            files.append(folder/"receipt.json")
            begin=read(folder/"begin.json")
            end=read(folder/"end.json")["ended"]
            require(begin["job"]==job and begin["seal"]==digest(CAL/"issued.json") and
                   last<=begin["started"]<=end<=log["end"],"Calibration lineage")
            last=end
            counts+=replay(start,folder,job,m["breakaway"],grasp,offset)
    return dict(grasp=int(counts[0]),carry=int(counts[1]),arrivals=36,placements=0,files=hashes(files,CAL))


@torch.no_grad()
def build(m):
    panel,net,banks=load_locked()
    before=fingerprint(panel,net)
    _,practice=gallery(banks)
    keys=[]
    errors=[]
    diagnostics=[]
    for j in m["scenes"]:
        packet=sensor_packet(CAL/"starts"/j["scene_id"])
        folders={x["command"]:CAL/"trials"/x["trial"] for x in j["jobs"]}
        hands=[_arrival(folders[c]) for c in COMMANDS]
        manual=[hand_packet(folders[c]) for c in COMMANDS]
        pred=infer(packet,panel,net,banks,alt=True)
        observed=substitute(panel,packet.nest_crop,pred["details"],hands)
        with no_files():
            keys.append(dino(net,packet.ws_pickup,packet.wr_start))
            risks=[]
            for s,entry in panel.items():
                v=observed[str(s)]
                scores=pred["arms"][str(s)]
                actual=entry.teacher.reader(*(torch.stack(seq) for seq in zip(*manual)))
                check_scores(entry,packet,actual,torch.tensor(scores["v3"]["transport"]),v)
                risks.append([float(np.mean(np.square(np.subtract(scores[k]["weighted"],v["weighted"]))))
                              for k in EXPERTS])
            errors.append(risks)
        diagnostics.append(dict(predicted={s:{k:row[k]["weighted"] for k in EXPERTS}
            for s,row in pred["arms"].items()},observed={s:r["weighted"] for s,r in observed.items()}))
    table=dict(keys=np.stack(keys),errors=np.array(errors),
               radius=np.array(max(distances(q,practice).min() for q in keys)))
    validate(table)
    require(fingerprint(panel,net)==before,"Frozen drift")
    return table,diagnostics


def main():
    registered()
    check="--check" in sys.argv
    require(check or not (OUT.exists() or (RUN/"lock.json").exists()),"Already sealed")
    spec=read(RUN/"calibration.json")
    lineage=provenance(spec)
    table,diag=build(spec)
    path=RUN/"selector.npz"
    if not check:
        f=io.BytesIO()
        np.savez(f,**table)
        publish(path,f.getvalue())
        write(CAL/"verification.json",lineage)
        write(CAL/"diagnostics.json",diag)
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)==set(table) and all(np.array_equal(z[k],v) for k,v in table.items()),"Selector drift")
    require(lineage==read(CAL/"verification.json") and diag==read(CAL/"diagnostics.json"),"Probe replay")
    if not check:
        write(RUN/"lock.json",hashes([path,CAL/"verification.json",CAL/"diagnostics.json",RUN/"precommit.json"],RUN))
    verify(RUN,read(RUN/"lock.json"))
    print("Verified 36 calibration arrivals, 0 placements and selector lock")


if __name__=="__main__":
    main()
