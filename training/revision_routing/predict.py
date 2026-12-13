"""Generate pre-contact alternatives without outcome or case labels as network inputs."""
import torch
from training.revision_study.contracts import COMMANDS, command, load_start
from training.revision_stage2.predict import load_panel, _score_seed
from training.revision_qualification.old_heads import _verify
from training.revision_discovery.forecast import load_refit,verify_fit
from training.revision_discovery.models import OldState
from training.revision_discovery.diagnose import pick
from .fit import OUT,read,require,verify,legacy,Scalar,apply,thumb

CASES=("current","legacy","transposed","bottleneck")
ACTIONS=("keep","scorer","forecast","hand")
EXTRAS=("remove","v3","direct","direct_aux","structured")


def load():
    verify_fit()
    _verify()
    verify(OUT,read(OUT/"fit.json"))
    result={}
    for s,e in load_panel().items():
        ck=torch.load(OUT/f"seed-{s}.pt",map_location="cpu",weights_only=True)
        require(s==ck["seed"] and ck["teacher"]==e.teacher.digest,"Model pairing changed")
        model=Scalar()
        model.load_state_dict(ck["model"])
        old=OldState()
        states=load_refit(e.teacher)
        old.load_state_dict(states["old"])
        result[s]=(e,legacy(s),model.eval().requires_grad_(False),old.eval().requires_grad_(False),states["norm"],ck)
    return result


def neighbors(mem,ws,wr,u,goal):
    dist=sum((mem[k]-thumb(x[:1])).square().mean((1,2)) for k,x in (("workspace",ws),("wrist",wr)))
    support=(u==mem["cmd"].T)&(goal[:,None,:]==mem["goal"][None,:,:]).all(2)
    require((support.sum(1)>=3).all().item(),"Missing archive coverage")
    return torch.argsort(dist.expand_as(support).masked_fill(~support,float("inf")),dim=1,stable=True)[:,:3]


@torch.no_grad()
def predict_one(bundle,start):
    e,(historical,_,adapter,repair),model,old,n,ck=bundle
    t=e.teacher
    xs=[z.expand(3,*z.shape) for z in (start.ws_pickup,start.wr_start,start.q_start,start.tip_start,
                                      start.carry_goal,start.nest_crop)]
    ws,wr,q,tip,goal,nest=xs
    u=torch.stack([command(k) for k in COMMANDS])
    z=t.base.encode_start(ws,wr,q,tip)
    roll=t.base.rollout(z,u,goal)
    tr=(roll["logit_lift"].sigmoid()*roll["logit_arr"].sigmoid()).flatten()
    args=(ws,wr,q,z,roll["z_lift"],u,goal)
    c=e.models["incumbent"].rollout(*args)["c_arr_hat"]
    c0=adapter.rollout(*args)["c_arr_hat"]
    k=neighbors(ck,ws,wr,u,goal)
    same,prior=[arr[k].mean(1) for arr in ck["code"]]
    constant=ck["code"][0].mean(0,keepdim=True).expand_as(c)
    v=t.head.fixture(nest)
    vv=apply(v,ck["norms"][2])
    scalar=ck["scalar"][k].mean(1)
    common=dict(hand=model.score(scalar,vv),remove=model.score(ck["scalar"].mean(0).expand_as(scalar),vv),
                v3=t.head(c,nest))
    peers=_score_seed(e,start)
    for arm in ("direct","direct_aux","structured"):
        common[arm]=torch.tensor(peers[arm]["logits"])
    result={}
    for case,code,new in zip(CASES,(c,c0,c[[1,0,2]],constant),(same,prior,same,constant),strict=True):
        if case=="legacy":
            current=historical(code,nest)
            updated=repair(code,nest)
            forecast=historical(new,nest)
        else:
            current=t.head(code,nest)
            updated=current+old(apply(code,(n["cm"],n["cs"])),apply(v,(n["vm"],n["vs"])))
            forecast=t.head(new,nest)
        logits=common|dict(keep=current,scorer=updated,forecast=forecast)
        result[case]={a:dict(choice=pick(x,tr),logits=x.tolist()) for a,x in logits.items()}
    require(result["current"]["keep"]["logits"]==peers["incumbent"]["logits"],"Reference drift")
    require(result["bottleneck"]["keep"]==result["bottleneck"]["forecast"],"Lost state leaked")
    return dict(transport=tr.tolist(),cases=result)


def issue(models,study,jobs):
    scores={}
    for j in jobs:
        path=study.start(j)
        start=load_start(path,j["carry_goal_pose"],path)
        scores[j["scene_id"]]={str(s):predict_one(m,start) for s,m in models.items()}
    for e,*_ in models.values():
        e.assert_frozen()
    return scores
