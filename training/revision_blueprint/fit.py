"""Lock and fit shadow models. This module never opens the IO execution rows."""
from time import perf_counter

import torch
from torch.nn import functional as F

from training.revision_study.fit import named_hashes
from training.revision_discovery.fit import pack
from training.revision_discovery.models import train_steps
from training.revision_forecast.fit import parents, load_panel, enc, BASE
from training.revision_sliding.review import labels
from training.fixture_b_zeroshot.common import seal
from . import archive, discovery
from .branches import Feasibility, forced_choice
from .repeat import HERE, OUT, ROOT, MASTER, COMMANDS, require, read, digest, write, verify

FIT = OUT/"shadow"


def menu(stage,seed):
    folder = BASE/stage
    verify(folder,read(folder/"decisions.sha256.json"))
    issued = read(folder/"sensor-decisions.json")
    jobs = sorted(read(folder/"manifest.json")["scenes"],key=lambda j:j["reset"])
    scores = [issued[j["scene_id"]]["panel"][str(seed)]["incumbent"] for j in jobs]
    require(all(r["commands_mm"]==list(COMMANDS) for r in scores),"Incomplete menu")
    fixed = read(folder/"decisions.json")["scenes"]
    require(all(issued[s]["panel"]==fixed[s]["seeds"] for s in issued),"Legacy replay differs")
    tensors = [torch.tensor([r[k] for r in scores]) for k in ("commands_mm","code","transport","seat")]
    return jobs, (*tensors,torch.ones_like(tensors[0],dtype=torch.bool))


def risk(seed):
    jobs,x = menu("train",seed)
    visual = labels()
    train = torch.tensor([[visual[j["branches"][str(c)]] for c in COMMANDS] for j in jobs],dtype=torch.float32)
    require(train.shape==(12,3) and torch.isfinite(train).all(), "Incomplete visual menus")
    y = 1-train.max(1).values
    require(y.unique().numel()==2, "No positive or negative menu")
    torch.manual_seed(82510+seed)
    net = Feasibility()
    log = train_steps(net,lambda:F.binary_cross_entropy_with_logits(net(*x),y),steps=120)
    dev,xdev = menu("development",seed)
    pick,baseline = forced_choice(xdev[2]*xdev[3])
    require(len(dev)==6, "Missing risk evaluation")
    return net.state_dict(),dict(train_no_win=int(y.sum()),trace=log,development=[
        dict(scene=j["scene_id"],fixed=float(a),learned=float(b),choice=int(c))
        for j,a,b,c in zip(dev,baseline,net(*xdev).sigmoid(),pick,strict=True)])


def sources():
    files = [HERE/f for f in ("repeat.py","fit.py","archive.py","branches.py","discovery.py")]
    for module in ("revision_discovery","revision_forecast","revision_encoders","revision_internals",
                   "revision_placement","revision_sliding","revision_study","revision_stage2"):
        files.extend((ROOT/"training"/module).glob("*.py"))
    files += [MASTER,ROOT/"plans/revision-blueprint-fit.md",ROOT/"plans/revision-blueprint.md",
              BASE/"fit.json",enc.OUT/"fit.json",OUT/"closed.json",OUT/"precommit.sha256.json",
              *[BASE/stage/"sensor-decisions.json" for stage in ("train","development")]]
    return seal(ROOT,sorted({p.relative_to(ROOT) for p in files}))


def run():
    enc.configure("cuda")
    start = perf_counter()
    require(read(OUT/"closed.json")["evaluation"]==digest(OUT/"evaluated.sha256.json"),"Missing closure")
    verify(OUT,read(OUT/"precommit.sha256.json"))
    verify(ROOT,read(OUT/"precommit.json")["sources"])
    parents()
    inv = discovery.data.inventory()
    net = enc.vit()
    baseline = named_hashes(net)
    require(baseline==read(enc.OUT/"features.json")["weights"][0],"Encoder version drift")
    bank = archive.packets(inv,net)
    batch = discovery.placement(net,inv)
    panel = load_panel()
    before = sources()
    protocol = dict(sources=before,encoder=enc.SHA,inventory=inv.summary()["digest"],
                    placement=batch["ids"],sessions=batch["sessions"],folds=batch["folds"].tolist(),
                    archive=bank["ids"],seeds=list(panel),arms=list(discovery.ARMS),
                    teacher={str(k):e.teacher.digest for k,e in panel.items()})
    FIT.mkdir(exist_ok=False)
    write(FIT/"protocol.json",protocol)
    write(FIT/"locked.json",seal(FIT,["protocol.json"]))
    print("Fit protocol sealed",digest(FIT/"locked.json"),flush=True)
    placements,transfers,objectives = [],[],[]
    for s,e in panel.items():
        raw = discovery.prepare(batch,e.teacher)
        path = FIT/f"seed-{s}"
        records = []
        for fold in (0,1,2,3,-1):
            state,record = discovery.run_fold(s,batch,raw,fold)
            records.append(record)
            name = "refit" if fold==-1 else f"fold-{fold}"
            write(path/f"{name}.json",record)
            pack(path/f"{name}.pt",state)
            print(s,name,len(record["held"]),round(perf_counter()-start,1),flush=True)
        placements.append(discovery.metrics(batch,records))
        write(path/"reader-lock.json",seal(path,["refit.pt","refit.json"]))
        verify(path,read(path/"reader-lock.json"))
        state = torch.load(path/"refit.pt",map_location="cpu",weights_only=True)
        metrics,maps = archive.transfer(bank,state)
        transfers.append(metrics)
        pack(path/"forecast.pt",maps)
        write(path/"transfer.json",metrics)
        h,r = risk(s)
        pack(path/"risk.pt",h)
        write(path/"risk.json",r)
        states,info = archive.train_forecast(inv,bank,e)
        pack(path/"objectives.pt",states)
        write(path/"objectives.json",info)
        objectives.append({k:v["mse"] for k,v in info["logs"].items()})
        e.assert_frozen()
        print(s,"archive complete",objectives[-1],flush=True)
    decision = discovery.screen(placements)
    decision.update(archive.admit(decision["placement"],transfers))
    decision.update(deployed="v3",confirmation=False)
    require(baseline==named_hashes(net) and before==sources(),"Source or backbone changed")
    verify(FIT,read(FIT/"locked.json"))
    write(FIT/"screen.json",dict(placement=placements,transfer=transfers,objectives=objectives,
           decision=decision,elapsed_s=perf_counter()-start,encoder_unchanged=True))
    write(FIT/"fit.json",seal(FIT,sorted(p.relative_to(FIT) for p in FIT.rglob("*") if p.is_file())))
    print(decision,flush=True)


if __name__=="__main__":
    run()
