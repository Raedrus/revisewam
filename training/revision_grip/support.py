"""Retrospective support check. Recorded offsets and fixture metadata never enter the learner."""
from collections import Counter
import torch
from tools.revision_archive_support import load_offset,measure
from .probe import table,load_panel,history,frozen
from .study import Grip, ROOT, require, read, verify, COMMANDS
from training.revision_study.fit import configure
from training.revision_study.contracts import image


@torch.no_grad()
def run():
    configure("cpu")
    study = Grip()
    study.choices(study.plan())
    out = study.out
    verify(out,{"evaluated.sha256.json":read(out/"closed.json")["evaluation"]})
    verify(out,read(out/"evaluated.sha256.json"))
    jobs = sorted((j for j in read(out/"results/rows.json") if j["layout"]=="near"), key=lambda j:j["reset"])
    rows,y,hands,nests = history()
    ids = [i for i,r in enumerate(rows) if r.side=="left" and r.split=="train"]
    require(len(ids)==48 and all(rows[i].source=="pool-b-fixture-a-v1" for i in ids),"Unexpected left practice")
    audit = {j["trial_id"]:j for h in read(ROOT/"outputs/pool-b-fixture-a-v1/audit/jobs.json")
             if h["split"]=="train" for j in h["jobs"] if j["side"]=="left"}
    require(set(audit)=={rows[i].trial_id for i in ids},"Unexpected study")
    offset = load_offset()
    practice = []
    for i in ids:
        r = rows[i]
        j = audit[r.trial_id]
        practice.append(dict(trial=r.trial_id,session=r.session,command=j["grasp_offset_mm"],lip=j["lip_x_mm"],
                             guide=j["guide_abs_x_mm"],seated=int(y[i]),offset=measure(offset,r.folder)))
    table("practice.csv",practice)
    for j in jobs:
        for k,cmd in enumerate(COMMANDS):
            path = out/"trials"/j["branches"][str(cmd)]
            estimate = measure(offset,path)
            require(abs(estimate-j["outcomes"][k]["held_offset"])<1e-4,"Different offset estimator")
    comparison,reference = [],[]
    for s,e in load_panel().items():
        t = e.teacher
        c,v,q = frozen(t,torch.stack([hands[i].wrist for i in ids]),torch.stack([hands[i].fingers for i in ids]),
                      torch.stack([nests[i] for i in ids]))
        held = torch.tensor([[a["session"]!=b["session"] for a in practice] for b in practice])
        def loo(x):
            return torch.cdist(x.double(),x.double()).masked_fill(~held,torch.inf).min(1).values
        dc,dv = loo(c),loo(v)
        for i,row in enumerate(practice):
            reference.append(dict(trial=row["trial"],seed=s,grip=float(dc[i]),fixture=float(dv[i])))
        for j in jobs:
            nest = image(study.start(j)/"prepickup-nest-crop.png")
            vn = t.head.fixture(nest[None])
            hd = torch.tensor(j["observed"][str(s)]["code"])
            dist = torch.cdist(hd.double(),c.double())
            dest = (v-vn).double().norm(dim=1).min()
            scores = t.head.scorer(c,vn.expand(len(ids),-1)).flatten()
            for k,cmd in enumerate(COMMANDS):
                ix = [idx for idx,row in enumerate(practice) if row["command"]==cmd]
                nearest = int(dist[k].argmin())
                comparison.append(dict(seed=s,reset=j["reset"],command=cmd,trial=j["branches"][str(cmd)],
                    grip=float(dist[k,nearest]),nearest=practice[nearest]["trial"],
                    grip_exceeds=int((dist[k,nearest]>dc).sum()),fixture=float(dest),
                    fixture_exceeds=int((dest>dv).sum()),median_practice_logit=float(torch.quantile(scores[ix],.5)),
                    measured_logit=j["observed"][str(s)]["logits"][k]))
        e.assert_frozen()
    table("distance.csv",comparison)
    table("training-reference.csv",reference)
    for cmd in COMMANDS:
        values = [r["offset"] for r in practice if r["command"]==cmd]
        print(cmd,min(values),max(values),[r["grip_exceeds"] for r in comparison if r["command"]==cmd])
    print("Fixture", [r["fixture_exceeds"] for r in comparison if r["command"]==12])


if __name__=="__main__":
    run()
