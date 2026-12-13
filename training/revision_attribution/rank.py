"""Rank once per captured start. No simulator, labels or manifest metadata in scoring."""
import time
from .protocol import OUT,checked,COMMANDS,hashes,verify,read,write,digest,require


def rank(folder,panel):
    import numpy as np
    from training.revision_sliding.audit import camera,no_files
    from training.revision_sliding.sensors import start
    from .decision import predict
    verify(folder,read(folder/"receipt.json"))
    views=[camera(folder/f"start-{k}.png") for k in ("workspace","wrist")]
    with np.load(folder/"encoders.npz") as z:
        q=z["q_start"]
    with no_files():
        packet=start(*views,q)
        details={str(s):predict(e,packet) for s,e in panel.items()}
        scores={s:d["weighted"] for s,d in details.items()}
    require(all(len(a)==3 and np.isfinite(a).all() for a in scores.values()),"Invalid scores")
    return dict(details=details,scores=scores,choices={s:COMMANDS[np.argmax(a)] for s,a in scores.items()})


def run(ids):
    import torch,cv2
    from training.revision_stage2.predict import load_panel,COMMANDS as bank
    require(tuple(bank)==COMMANDS,"Unexpected menu")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    panel=load_panel()
    require(set(panel)=={0,1,2},"Missing seed")
    with torch.no_grad():
        result={sid:rank(OUT/"starts"/sid,panel) for sid in ids}
        for e in panel.values():
            e.assert_frozen()
    return result


def issue():
    ids=[j["scene_id"] for j in checked()["scenes"]]
    require(not (OUT/"audit/attempts").exists(),"Motion already started")
    scores=run(ids)
    write(OUT/"decisions.json",dict(commands=list(COMMANDS),scenes=scores,issued=time.time_ns()))
    files=[OUT/"precommit.sha256.json",OUT/"decisions.json"]
    files+=[OUT/"starts"/sid/"receipt.json" for sid in ids]
    files+=[OUT/"interventions"/f"capture-{sid}.json" for sid in ids]
    files+=[OUT/"audit/capture-geometry"/f"{sid}.json" for sid in ids]
    files+=[OUT/"audit/support"/f"capture-{sid}.json" for sid in ids]
    seal=OUT/"decisions.sha256.json"
    write(seal,hashes(files,OUT))
    verify(OUT,read(seal))
    require(run(ids[::-1])==scores,"Reverse replay mismatch")
    write(OUT/"readback.json",dict(seal=digest(seal),verified_ns=time.time_ns(),starts=len(ids),exact=True))
    print("Frozen decisions reproduced",len(ids),flush=True)


if __name__=="__main__":
    issue()
