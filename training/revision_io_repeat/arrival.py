"""Reproduce observed-hand scores with wrist RGB and the two finger encoders only."""
import csv
import json
import numpy as np
import torch

from training.revision_forecast.fit import Frozen,load_panel,enc
from training.revision_study.decide import rank
from training.revision_sliding.audit import camera,no_files
from training.revision_sliding.sensors import rgb,load
from training.world_model.dataset import WRIST_HAND_CROP_FRAC
from training.revision_discovery.data import checked_save
from .study import Repeat,OUT,REPORT,COMMANDS,read,verify,require


@torch.no_grad()
def run():
    enc.configure("cpu")
    st=Repeat()
    st.choices(st.plan())
    verify(OUT,read(OUT/"evaluated.sha256.json"))
    entries=load_panel()
    heads={str(s):Frozen(e) for s,e in entries.items()}
    with (REPORT/"choices.csv").open() as stream:
        ref={(r["scene"],r["seed"]):r for r in csv.DictReader(stream) if r["arm"]=="measured"}
    n=0
    for j in read(OUT/"results/rows.json"):
        if not j["observed"]:
            continue
        sid=j["scene_id"]
        nest=load(st.start(j)).nest_crop.expand(3,-1,-1,-1)
        wrist,fingers=[],[]
        for cmd in COMMANDS:
            path=OUT/"trials"/j["branches"][str(cmd)]
            wrist.append(rgb(camera(path/"arrival-wrist.png"),WRIST_HAND_CROP_FRAC))
            with np.load(path/"encoders.npz",allow_pickle=False) as a:
                fingers.append(torch.from_numpy(a["q_arrival_hist"][-4:,7:9].copy()))
        w,f=torch.stack(wrist),torch.stack(fingers)
        with no_files():
            for s,head in heads.items():
                code=head.t.reader(w,torch.cat([f,f.sum(2,keepdim=True)],dim=2))
                z=head(code,head.t.head.fixture(nest))
                scores=rank(COMMANDS,torch.tensor(j["seeds"][s]["incumbent"]["transport"]),z)
                require(code.tolist()==j["observed"][s]["code"],"Reader differs")
                prior=ref[sid,s]
                require(scores["seat"]==[float(prior[f"seat_{cmd}"]) for cmd in COMMANDS]
                        and scores["choices"]["weighted"]==int(prior["choice"]),"Hindsight drift")
                head.check()
                n+=1
    require(len(ref)==n,"Missing comparison")
    record=dict(seed_start_pairs=n,exact=True,arrival_inputs=["wrist RGB","four pairs of finger readings"],
                use="after-pickup diagnostic only")
    checked_save(REPORT/"arrival.json",(json.dumps(record,indent=2,sort_keys=True)+"\n").encode())
    print(record)


if __name__=="__main__":
    run()
