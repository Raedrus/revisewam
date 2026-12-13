"""Replay first choices from RGB and joints only. No grade, handoff or trial ID in rank()."""
import torch
from training.revision_forecast.predict import models, infer, enc, named_hashes, cells
from training.revision_sliding.sensors import start
from training.revision_sliding.audit import camera, no_files
from training.revision_study.contracts import command
from training.revision_encoders.fit import GridGrip
from training.revision_discovery.data import checked_save
import numpy as np
import json

from .archive import linear_predict
from .branches import regions, forced_choice
from .discovery import restore, scale, READERS
from .repeat import OUT, ROOT, ORIGINAL, require, read, verify, digest, write, COMMANDS
from .fit import FIT


def load(seed, teacher):
    path = FIT/f"seed-{seed}"
    verify(path,read(path/"reader-lock.json"))
    def get(name):
        return torch.load(path/(name+".pt"),map_location="cpu",weights_only=True)
    state = get("refit")
    require(read(FIT/"protocol.json")["teacher"][str(seed)]==teacher.digest, "Wrong teacher")
    objectives = {}
    for name,weights in get("objectives").items():
        net = GridGrip("dino_early")
        net.load_state_dict(weights,strict=True)
        objectives[name] = net.eval().requires_grad_(False)
    return restore(state),state["stats"],get("forecast"),objectives


def rank(views,q,bundle,net,loaded):
    obs = start(*views,q)
    original = infer(bundle,net,obs)
    grid = enc.extract(net,obs.ws_pickup[None])[0].expand(3,-1,-1,-1)
    tokens = regions(enc.extract(net,obs.nest_crop[None])[0]).expand(3,-1,-1)
    index = torch.tensor(cells(COMMANDS,obs.carry_goal))
    commands = torch.stack([command(c) for c in COMMANDS])
    ws,wr,joints,tip,goal,nest = [x.expand(3,*x.shape) for x in (
        obs.ws_pickup, obs.wr_start, obs.q_start, obs.tip_start, obs.carry_goal, obs.nest_crop)]
    results = {}
    for seed,(entry,_,_) in bundle.items():
        models,stats,maps,objectives = loaded[seed]
        teacher = entry.teacher
        v = teacher.head.fixture(nest)
        ref = original["panel"][str(seed)]["incumbent"]
        prior = original["forecasts"][str(seed)]["dino"]
        t = torch.tensor(ref["transport"])
        code = torch.tensor(prior["code"])
        c = scale(code,stats,"c")
        vn = scale(v,stats,"v")
        tn = scale(tokens,stats,"tokens")
        keep = teacher.head.scorer(code,v).flatten()
        old = keep+models["old"](c,vn)
        logits = dict(v3=torch.tensor(ref["logits"]),dino=keep,old=old,wide=old+models["wide"](c,vn))
        for name in ("fixed","attention","attention_pair"):
            logits[name] = old+models[name](c,tn)
        for name in READERS:
            predicted = linear_predict(maps[name],grid,index).float()
            logits[name] = old+models[name].term(predicted,vn)
        z = teacher.base.encode_start(ws,wr,joints,tip)
        zl = teacher.base.step_grasp(z,commands)[0]
        for name,model in objectives.items():
            code = model(grid,wr,joints,z,zl,commands,goal)["c_arr_hat"]
            logits[name] = teacher.head.scorer(code,v).flatten()
        scores = {k:t*l.sigmoid() for k,l in logits.items()}
        for arm in ("direct","direct_aux"):
            scores[arm] = torch.tensor(original["panel"][str(seed)][arm]["weighted"])
        picks,risks = forced_choice(torch.stack(list(scores.values())))
        require(int(picks[0])==ref["choices"]["weighted"],"Incumbent replay mismatch")
        results[str(seed)] = {k:dict(choice=int(p),risk=float(r),scores=a.tolist()) for (k,a),p,r
                              in zip(scores.items(),picks,risks,strict=True)}
        entry.assert_frozen()
    return original,results


@torch.no_grad()
def run():
    verify(FIT,read(FIT/"fit.json"))
    verify(ROOT,read(FIT/"protocol.json")["sources"])
    bundle,net = models(),enc.vit()
    initial = named_hashes(net)
    enc.extract(net,torch.zeros(1,3,128,128))
    loaded = {s:load(s,e.teacher) for s,(e,_,_) in bundle.items()}
    result = {}
    for bank in (ORIGINAL,OUT):
        ref = read(bank/"issued.json")
        require(digest(bank/"issued.json")==read(bank/"replayed.json")["hash"], "Ranking changed")
        receipts = read(bank/"decisions.sha256.json")
        for sid in reversed(sorted(ref)):
            path = bank/"starts"/sid
            require(digest(path/"receipt.json")==receipts[f"starts/{sid}/receipt.json"],"Changed start")
            verify(path,read(path/"receipt.json"))
            views = [camera(path/f"start-{v}.png") for v in ("workspace","wrist")]
            with np.load(path/"encoders.npz",allow_pickle=False) as a:
                q = a["q_start"].copy()
            with no_files():
                original,choices = rank(views,q,bundle,net,loaded)
            require(original==ref[sid] and sid not in result,"Changed forecast or duplicate scene")
            result[sid] = choices
    require(len(result)==46 and named_hashes(net)==initial, "Missing sensor replays or changed ViT")
    path = OUT/"shadow-rankings.json"
    checked_save(path,(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
    info = dict(rankings=digest(path),fit=digest(FIT/"fit.json"),starts=len(result),exact=True)
    checked_save(OUT/"shadow-lock.json",(json.dumps(info,sort_keys=True,indent=2)+"\n").encode())
    print(info)


if __name__=="__main__":
    run()
