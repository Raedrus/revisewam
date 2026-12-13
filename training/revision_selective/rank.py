"""One-time issue plus lossless readback of all alternatives. No access to test hands."""
import time,json,tempfile,shutil
from pathlib import Path
import torch
import numpy as np
from training.revision_adaptation.rank import infer,load_locked
from training.revision_adaptation.adapters import dino,fingerprint
from training.revision_adaptation.guard import no_files
from .protocol import (RUN,OUT,ARMS,COMMANDS,read,verify,write,hashes,require,digest,checked)
from .boundary import sensor_packet
from .routing import choose,gallery,validate


def route(packet,panel,net,banks,table,images,alt=False):
    result=infer(packet,panel,net,banks,alt)
    with no_files():
        key=dino(net,packet.ws_pickup,packet.wr_start)
        pick=choose(key,*images,table,alt)
        for s,selection in pick["seeds"].items():
            arms=result["arms"][s]
            for name,source in selection["routes"].items():
                arms[name]=arms[source]
            require(set(arms)==set(ARMS),"Missing endpoints")
        result["routing"]=pick
    return json.loads(json.dumps(result,allow_nan=False))


def stripped(folder):
    with tempfile.TemporaryDirectory() as name:
        p=Path(name)
        for k in ("workspace","wrist"):
            shutil.copyfile(folder/f"start-{k}.png",p/f"start-{k}.png")
        with np.load(folder/"encoders.npz",allow_pickle=False) as z:
            np.savez(p/"encoders.npz",q_start=z["q_start"])
        for key in ("terminal.json","arrival-wrist.png","setup.json","ground-truth.json"):
            (p/key).write_bytes(b"invalid")
        return sensor_packet(p)


@torch.no_grad()
def run(ids,alt=False):
    verify(RUN,read(RUN/"lock.json"))
    with np.load(RUN/"selector.npz",allow_pickle=False) as z:
        table={k:z[k] for k in z.files}
    validate(table)
    panel,net,banks=load_locked()
    before=fingerprint(panel,net)
    images=gallery(banks)
    results={}
    for sid in ids:
        path=OUT/"starts"/sid
        verify(path,read(path/"receipt.json"))
        packet=(stripped if alt else sensor_packet)(path)
        results[sid]=route(packet,panel,net,banks,table,images,alt)
    require(fingerprint(panel,net)==before,"Model drift")
    return results


def issue():
    spec=checked()
    require(not (OUT/"audit/attempts").exists(),"Early execution")
    ids=[x["scene_id"] for x in spec["scenes"]]
    require(len(set(ids))==56,"Incomplete sample")
    files=[OUT/"decisions.json"]
    for sid in ids:
        files.extend([OUT/"starts"/sid/"receipt.json",OUT/"interventions"/f"capture-{sid}.json",
                      OUT/"audit/capture-geometry"/f"{sid}.json",OUT/"audit/support"/f"capture-{sid}.json"])
    t=time.perf_counter()
    values=run(ids)
    write(OUT/"decisions.json",dict(issued=time.time_ns(),commands=list(COMMANDS),scenes=values,
          issue_seconds=time.perf_counter()-t,lock=digest(RUN/"lock.json")))
    seal=OUT/"decisions.sha256.json"
    write(seal,hashes(files,OUT))
    verify(OUT,read(seal))
    require(run(ids[::-1],True)==read(OUT/"decisions.json")["scenes"],"Independent replay mismatch")
    write(OUT/"readback.json",dict(verified_ns=time.time_ns(),seal=digest(seal),exact=True,
          arms=ARMS,starts=len(ids),seed_arm_menus=len(ids)*3*len(ARMS)))
    print("All 56 starts and 17 arms issued. Stripped reverse replay passed.")


if __name__=="__main__":
    issue()
