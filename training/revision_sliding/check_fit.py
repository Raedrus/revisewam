"""Refit every fixed endpoint on the visual training data. Compare all weights."""
import torch
from .fit import inputs,configure,load_panel,frozen,train
from .study import BASE,ROOT,read,verify,require


def run():
    configure("cpu")
    verify(BASE,read(BASE/"fit.json"))
    verify(ROOT,read(BASE/"fit-plan.json")["sources"])
    w,f,n,y,keys,new=inputs()
    require([t[2] for t in new]==read(BASE/"fit-plan.json")["ids"],"Changed eligibility")
    for s,e in load_panel().items():
        c,v,q=frozen(e.teacher,w,f,n)
        for fold in (0,1,2,None):
            states,log=train(s,c,v,q,w,f,y,keys,new,fold)
            name=f"seed-{s}-"+("full" if fold is None else f"fold-{fold}")
            stored=torch.load(BASE/f"models/{name}.pt",map_location="cpu",weights_only=True)
            require(stored["teacher"]==e.teacher.digest and log==read(BASE/f"models/{name}.json"),"Fit drift")
            torch.testing.assert_close(states,stored["states"],rtol=0,atol=0)
            print(name,"exact")
        e.assert_frozen()


if __name__=="__main__":
    run()
