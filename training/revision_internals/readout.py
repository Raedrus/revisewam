"""Post hoc action check of all fixed layer probes. No model or layer selection."""
import csv
import torch
from .fit import OUT, REPORT, ROOT, configure, read, verify, inventory, load_panel, require
from .trace import SETS, archive, rack, replay
from .evaluate import save, decode, metric
from training.revision_study.contracts import COMMANDS


@torch.no_grad()
def run():
    configure("cpu")
    verify(OUT,read(OUT/"fit.json"))
    verify(ROOT,read(OUT/"fit-plan.json")["sources"])
    data = inventory()
    train = archive(data,"train")
    cohorts = {k:rack(k) for k in SETS}
    with (REPORT/"layers.csv").open() as stream:
        ref = {(int(x["seed"]),x["cohort"],x["layer"]):float(x["mse"]) for x in csv.DictReader(stream)}
    rows,choices = [],[]
    for seed,entry in load_panel().items():
        src = replay(entry,train)
        for name,sample in cohorts.items():
            f = replay(entry,sample)
            nets = [k for k in src if k not in ("transport","target")]
            vectors = torch.stack([decode(train.keys,sample.keys,src[k],src["target"],f[k]) for k in nets])
            v = entry.teacher.head.fixture(sample.nest)
            logits = entry.teacher.head.scorer(vectors.flatten(0,1),v.repeat(len(nets),1)).reshape(len(nets),-1,3)
            values = logits.sigmoid()*f["transport"].reshape(1,-1,3)
            for layer,code,scores in zip(nets,vectors,values,strict=True):
                stats = metric(f["target"],code,sample.pairs)
                if sample.pairs:
                    require(stats["mse"]==ref[seed,name,layer],"Changed pre-existing probe")
                tag = dict(seed=seed,cohort=name,layer=layer)
                n = 0
                for j,x in zip(sample.jobs,scores,strict=True):
                    i = int(x.argmax())
                    ok = int(j["status"][i]=="seated")
                    n += ok
                    choices.append(tag|dict(scene=j["scene_id"],reset=j["reset"],body=j["body_mm"],
                                           choice=COMMANDS[i],seated=ok,minus12=float(x[0]),plus12=float(x[1]),
                                           plus32=float(x[2])))
                rows.append(tag|dict(hits=n,starts=len(sample.jobs))|stats)
            print(seed,name,[(r["layer"],r["hits"]) for r in rows[-len(nets):]],flush=True)
        entry.assert_frozen()
    save("readout",rows)
    save("readout-choices",choices)


if __name__=="__main__":
    run()
