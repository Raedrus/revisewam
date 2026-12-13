"""Start-only path. No job, destination ID, stored crop, tip, or future observation."""
import cv2
import numpy as np
import torch
from training.rack_skills import localize_rack_scene,tip_pose
from training.fixture_b_zeroshot.scene_runner import nest_crop
from training.revision_study.contracts import Start,GOALS,COMMANDS,PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC
from training.revision_study.decide import rank
from training.revision_stage2.predict import load_panel,_score_seed
from training.revision_placement.fit import module
from .study import BASE,require,verify,read


def rgb(t,region=None):
    if region:
        h,w=t.shape[:2]
        x,y,r,b=[round(f*n) for f,n in zip(region,(w,h,w,h),strict=True)]
        t=t[y:b,x:r]
    return torch.from_numpy(cv2.resize(t,(128,128),interpolation=cv2.INTER_AREA).transpose(2,0,1)).float()/255.


def station(xy):
    d=np.linalg.norm(np.asarray(GOALS)[:,:2]-xy,axis=1)
    require(np.isfinite(d).all() and d.min()<.035 and (d<.035).sum()==1,"No unique calibrated station")
    return GOALS[int(d.argmin())]


def start(workspace,wrist,q):
    require(workspace.dtype==wrist.dtype==np.uint8 and workspace.shape==wrist.shape
            and workspace.ndim==3 and workspace.shape[2]==3,"Invalid RGB")
    require(q.shape==(9,) and q.dtype==np.float32 and np.isfinite(q).all(),"Invalid joints")
    goal=station(localize_rack_scene(workspace,wrist,q)["nest_xy"])
    return Start(rgb(workspace,PICKUP_WS_CROP_FRAC),rgb(wrist,WRIST_START_CROP_FRAC),
                 torch.from_numpy(q.copy()),torch.tensor(tip_pose(q)[0],dtype=torch.float32),
                 torch.tensor(goal,dtype=torch.float32),rgb(nest_crop(workspace,goal)))


def load(folder):
    def camera(view):
        return cv2.cvtColor(cv2.imread(str(folder/f"start-{view}.png")),cv2.COLOR_BGR2RGB)
    with np.load(folder/"encoders.npz",allow_pickle=False) as enc:
        q=enc["q_start"]
    return start(camera("workspace"),camera("wrist"),q)


def correction(entry,ck,record,nest):
    require(ck["teacher"]==entry.teacher.digest and ck["seed"]==entry.teacher.seed,"Unpaired model")
    states=ck["states"]
    def norm(t,k):
        mu,scale=states["norm"][k]
        return ((t-mu)/scale).clamp(-6,6)
    c=norm(torch.tensor(record["code"]),"c")
    v=norm(entry.teacher.head.fixture(nest.expand(3,*nest.shape)),"v")
    q=torch.tensor(record["logits"])
    scores={}
    for arm in ("scorer","capacity"):
        head=module(arm)
        head.load_state_dict(states[arm])
        q=q+head.eval().requires_grad_(False)(c,v)
        scores[arm]=rank(COMMANDS,torch.tensor(record["transport"]),q)
    return scores


@torch.no_grad()
def infer(panel,obs,models):
    results={str(s):_score_seed(e,obs) for s,e in panel.items()}
    corrected={str(s):correction(panel[s],ck,results[str(s)]["incumbent"],obs.nest_crop)
               for s,ck in models.items()}
    return dict(panel=results,corrected=corrected)


def issue(study,plan):
    panel=load_panel()
    models={}
    if study.stage=="development":
        verify(BASE,read(BASE/"fit.json"))
        models={s:torch.load(BASE/f"models/seed-{s}-full.pt",map_location="cpu",weights_only=True) for s in panel}
    return {j["scene_id"]:infer(panel,load(study.start(j)),models) for j in plan["scenes"]}
