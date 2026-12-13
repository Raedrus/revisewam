"""Apply the sealed scoring copies to the paired slide without any refit."""
import sys
import torch
import numpy as np
from PIL import Image
from .collect import OUT, ROOT, CODE, digest, verify, read, write, require, seal
from .fit import evaluate, tensors, frozen, load_panel, configure, image, _arrival
from .transfer import Matched
from .report import slide, table, ARMS, COMMANDS


@torch.no_grad()
def lock(study):
    folder = study.out
    jobs = study.plan()["scenes"]
    verify(OUT,read(OUT/"fit.json"))
    verify(ROOT,read(OUT/"fit-plan.json")["sources"])
    paths = [CODE/"matched.py", CODE/"report.py", OUT/"fit.json"]
    ids,hands,nests=[],[],[]
    for j in jobs:
        nest=study.start(j)/"prepickup-nest-crop.png"
        paths.append(nest)
        for cmd in COMMANDS:
            tid=j["branches"][str(cmd)]
            trial=folder/"trials"/tid
            ids.append(tid)
            hands.append(_arrival(trial))
            nests.append(image(nest))
            paths.extend([trial/"arrival-wrist.png",trial/"encoders.npz"])
    require(len(set(ids))==len(ids)==9,"Incomplete comparison")
    w=torch.stack([h.wrist for h in hands])
    f=torch.stack([h.fingers for h in hands])
    scores={}
    for seed,e in load_panel().items():
        ck=torch.load(OUT/f"models/seed-{seed}-full.pt",map_location="cpu",weights_only=True)
        require(ck["teacher"]==e.teacher.digest and ck["seed"]==seed,"Teacher pairing")
        c,v,q=frozen(e.teacher,w,f,torch.stack(nests))
        x,_=tensors(c,v,w,f,stats=ck["states"]["norm"])
        pred=evaluate(ck["states"],x,q)
        scores[str(seed)]={tid:dict(code=c[i].tolist(),logits={a:float(z[i]) for a,z in pred.items()})
                           for i,tid in enumerate(ids)}
        e.assert_frozen()
    result=dict(sources=seal(ROOT,[p.relative_to(ROOT) for p in paths]),scores=scores)
    path=folder/"readouts.json"
    if path.exists():
        require(read(path)==result,"Readout drift")
    else:
        require(not (folder/"results").exists(),"Too late to lock")
        write(path,result)
    return scores


def compare(study,scores):
    folder=study.out
    verify(folder,{"evaluated.sha256.json":read(folder/"closed.json")["evaluation"]})
    verify(folder,read(folder/"evaluated.sha256.json"))
    verify(OUT/"development",read(OUT/"development/closed.json"))
    extra=read(folder/"extra.json")
    jobs=sorted(read(folder/"results/rows.json"),key=lambda j:j["reset"])
    trials,choices=[],[]
    for j in jobs:
        orig=OUT/"development/starts"/j["matched_scene"]
        verify(orig,read(orig/"receipt.json"))
        start=study.start(j)
        with np.load(orig/"encoders.npz") as a,np.load(start/"encoders.npz") as b:
            require(all(np.array_equal(a[k],b[k]) for k in a.files),"Initial joint mismatch")
        diffs={}
        for name in ("start-workspace","start-wrist","prepickup-nest-crop"):
            def rgb(p):
                return np.asarray(Image.open(p/f"{name}.png"),dtype=np.int16)
            diffs[name]=float(np.abs(rgb(orig)-rgb(start)).mean())
        for cmd,ev,trace,status in zip(COMMANDS,j["outcomes"],j["traces"],j["status"],strict=True):
            trials.append(dict(reset=j["reset"],command=cmd,trial=ev["trial_id"],arrived=ev["arrived"],
                offset=ev["held_offset"],depth=ev["depth_mm"],status=status,stop=trace.get("stop_type"),
                released=trace.get("released"),steps=trace.get("total_commands",0),
                error=trace.get("max_command_abs_error",0),**diffs))
    for seed,panel in scores.items():
        for arm in ARMS:
            for j in jobs:
                if not j["observed"]:
                    continue
                row=slide([j],panel,seed,arm)[0]
                for key,model in (("incumbent",j["seeds"][seed]["incumbent"]),
                                  ("dino",extra[j["scene_id"]][seed]["dino"])):
                    cmd=model["choices"]["weighted"]
                    row[key]=cmd
                    row[key+"_seat"]=int(j["status"][COMMANDS.index(cmd)]=="seated")
                choices.append(row)
    table("matched-executions.csv",trials)
    if choices:
        table("matched-scores.csv",choices)


if __name__=="__main__":
    configure("cpu")
    study=Matched()
    scores=lock(study)
    if sys.argv[1]=="report":
        compare(study,scores)
