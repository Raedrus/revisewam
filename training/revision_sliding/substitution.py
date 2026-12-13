"""Verify the selective swap of forecast vs measured grip in the same frozen head."""
import torch
from .study import BASE,read,require,verify,COMMANDS
from .report import read_jobs,save
from .sensors import load,load_panel,correction


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    verify(BASE,read(BASE/"fit.json"))
    verify(BASE,read(BASE/"scores-lock.json"))
    issued=read(BASE/"development/sensor-decisions.json")
    measured=read(BASE/"scores.json")["predictions"]
    jobs=read_jobs("development")
    results=[]
    for seed,e in load_panel().items():
        s=str(seed)
        ck=torch.load(BASE/f"models/seed-{s}-full.pt",map_location="cpu",weights_only=True)
        for j in jobs:
            sid=j["scene_id"]
            nest=load(BASE/"development/starts"/sid).nest_crop
            before=issued[sid]["panel"][s]["incumbent"]
            after=j["observed"][s]
            require(before["transport"]==after["transport"],"Transport drift")
            p=correction(e,ck,before,nest)
            require(p==issued[sid]["corrected"][s],"Different advance scores")
            m=correction(e,ck,after,nest)
            for arm in p:
                for k,h in enumerate(COMMANDS):
                    tid=j["branches"][str(h)]
                    require(abs(m[arm]["logits"][k]-measured[s][tid]["logits"][arm])<1e-4,
                            "Measured score mismatch")
                    results.append(dict(seed=seed,reset=j["reset"],arm=arm,cmd=h,seated=int(j["status"][k]=="seated"),
                        code_error=float(torch.dist(torch.tensor(before["code"][k]),torch.tensor(after["code"][k]))),
                        prediction=p[arm]["seat"][k],observed=m[arm]["seat"][k],transport=before["transport"][k],
                        prediction_choice=p[arm]["choices"]["weighted"],observed_choice=m[arm]["choices"]["weighted"]))
        e.assert_frozen()
    save("substitution",results)


if __name__=="__main__":
    run()
