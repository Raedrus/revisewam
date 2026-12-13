"""Replay all frozen rankings from anonymous copies of just RGB and nine joints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from training.revision_discovery.data import checked_save
from training.revision_forecast.predict import predict_folders
from .study import Repeat,OUT,REPORT,N,LOCAL,read,verify,digest,require


def run():
    st=Repeat()
    plan=st.plan()
    st.choices(plan)
    verify(OUT,read(OUT/"decisions.sha256.json"))
    require(read(OUT/"replayed.json")["hash"]==digest(OUT/"issued.json"),"Broken decision lineage")
    ids=list(reversed(sorted(j["scene_id"] for j in plan["scenes"])))
    require(len(set(ids))==N+LOCAL,"Incomplete starts")
    with TemporaryDirectory() as temp:
        inputs=[]
        for i,sid in enumerate(ids):
            src=OUT/"starts"/sid
            tempdir=Path(temp)/str(i)
            tempdir.mkdir()
            for rgb in ("start-workspace.png","start-wrist.png"):
                (tempdir/rgb).write_bytes((src/rgb).read_bytes())
            with np.load(src/"encoders.npz",allow_pickle=False) as a:
                q=a["q_start"]
            require(q.shape==(9,) and np.isfinite(q).all(),"Invalid joints")
            np.savez(tempdir/"encoders.npz",q_start=q)
            inputs.append((i,tempdir))
        replay=predict_folders(inputs)
    reference=read(OUT/"issued.json")
    require(all(replay[i]==reference[k] for i,k in enumerate(ids)),"Extra field dependency")
    info=dict(exact=True,starts=len(ids),seeds=[0,1,2],input=["start-workspace.png","start-wrist.png","q_start"],
              source_sha256=digest(OUT/"issued.json"),anonymized=True,derived_fields_removed=True)
    checked_save(REPORT/"isolated.json",(json.dumps(info,sort_keys=True,indent=2)+"\n").encode())
    print(info)


if __name__=="__main__":
    run()
