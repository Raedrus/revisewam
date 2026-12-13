"""Check whether pooling the right-side practices fills the left grip gaps."""
import torch
from tools.revision_archive_support import load_offset,measure
from .probe import table,load_panel,history,frozen,N
from .study import Grip,require,read,verify,COMMANDS
from training.revision_study.fit import configure


@torch.no_grad()
def run():
    configure("cpu")
    study = Grip()
    study.choices(study.plan())
    out = study.out
    verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    near = sorted((j for j in read(out/"results/rows.json") if j["layout"]=="near"),key=lambda j:j["reset"])
    rows,y,hands,nests = history()
    train = rows[:N]
    require(len(train)==224 and all(r.split=="train" for r in train),"Train records")
    func = load_offset()
    practice = [dict(trial=r.trial_id,side=r.side,source=r.source,session=r.session,
                offset=measure(func,r.folder),seated=int(y[i])) for i,r in enumerate(train)]
    table("all-practice.csv",practice)
    readings = []
    for s,e in load_panel().items():
        c,v,q = frozen(e.teacher,torch.stack([h.wrist for h in hands[:N]]),
                       torch.stack([h.fingers for h in hands[:N]]),torch.stack(nests[:N]))
        allowed = torch.tensor([[r.session!=a.session for a in train] for r in train])
        ref = torch.cdist(c.double(),c.double()).masked_fill(~allowed,torch.inf).min(1).values
        for j in near:
            hd = torch.tensor(j["observed"][str(s)]["code"])
            d = torch.cdist(hd.double(),c.double())
            for i,cmd in enumerate(COMMANDS):
                k = int(d[i].argmin())
                target = j["outcomes"][i]["held_offset"]
                readings.append(dict(seed=s,reset=j["reset"],command=cmd,grip=float(d[i,k]),
                     exceeds=int((d[i,k]>ref).sum()),nearest=practice[k]["trial"],source=train[k].source,
                     offset=target,closest_offset_gap=min(abs(t["offset"]-target) for t in practice)))
        e.assert_frozen()
    table("all-distance.csv",readings)
    for cmd in COMMANDS:
        print(cmd,[(r["exceeds"],round(r["closest_offset_gap"],3)) for r in readings if r["command"]==cmd])


if __name__=="__main__":
    run()
