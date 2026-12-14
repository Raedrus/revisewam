"""Measured auxiliary targets with explicit transition and episode masks."""
from dataclasses import dataclass
from hashlib import sha256
import torch
from torch.nn import functional as F
import numpy as np
from .contracts import DEST,check
from .dynamics import mean_if_valid


def weights_digest(model):
    h=sha256()
    for key,v in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(str((v.shape,v.dtype)).encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def cells(data,key,device,shape=None,dtype=np.float32):
    if shape is None:
        shape=next(item[key].shape for item in data if key in item)
    v=np.stack([item[key] if key in item else np.zeros(shape,dtype) for item in data])
    check(v.shape==(len(data),*shape),"Target shape "+key)
    return torch.from_numpy(v).to(device)


def present(data,key,device):
    return torch.as_tensor([key in x for x in data],dtype=torch.bool,device=device)


def first(data,k,width,device):
    return torch.from_numpy(np.stack([x[k][0] if k in x else np.zeros(width,np.float32)
                                      for x in data])).to(device)


def picture(items,key,device):
    return cells(items,key,device,shape=(128,128,3),dtype=np.uint8).permute(0,3,1,2).float()/255


def hands(items,prefix,device):
    return {k:val for k,val in zip(("hand","finger","patch"),(
        picture(items,prefix+"_hand",device),cells(items,prefix+"_finger",device,(4,5)),
        cells(items,prefix+"_patch",device,(16,384))))}


def endpoint(items,prefix,device):
    q=cells(items,prefix+"_q",device,(9,))
    xyz=cells(items,prefix+"_tip",device,(3,))
    return torch.cat([xyz,q[:,7:].sum(-1,keepdim=True)],-1)


def upstream(items,device):
    check(items and all("transport" in it and "outcome" not in it and "nest" not in it for it in items),
          "Pool A boundary")
    data=dict(x0=first(items,"step0_x",83,device),a=first(items,"step0_goal",6,device),
              g=torch.tensor(DEST,device=device,dtype=torch.float32).expand(len(items),3),
              xL=first(items,"step1_x",83,device),view=cells(items,"view",device,(768,)),
              y=cells(items,"transport",device,(3,)),key=cells(items,"key",device,(12288,)),
              entered=present(items,"step1_x",device),eL=endpoint(items,"lift",device),
              eA=endpoint(items,"arrival",device),validL=present(items,"lift_q",device),
              validA=present(items,"arrival_q",device),arrival_q=cells(items,"arrival_q",device,(9,)))
    data.update({"L"+k:v for k,v in hands(items,"lift",device).items()})
    data.update({"A"+k:v for k,v in hands(items,"arrival",device).items()})
    check(torch.all(data["entered"]==(data["y"][:,1]==1)),"Carry exposure mismatch")
    check(torch.all(~data["validA"]|data["entered"]),"No carry command")
    return data


def downstream(items,device):
    check(items and all("outcome" in it and "action" not in it and "transport" not in it
                        and "step0_x" not in it and "step1_x" not in it for it in items),"Pool B boundary")
    data=hands(items,"arrival",device)
    goal=torch.tensor(DEST,device=device,dtype=torch.float32).expand(len(items),3)
    terminal=endpoint(items,"exit",device)
    terminal[:,:3]-=endpoint(items,"arrival",device)[:,:3]
    data.update(nest=picture(items,"nest",device),g=goal,
           entry=first(items,"step2_x",83,device),entered=present(items,"step2_x",device),
           y=cells(items,"outcome",device,(2,)),terminal=terminal,
           valid_end=present(items,"exit_q",device),
           withdrew=cells(items,"withdrew",device,()),
           exit_wrist=F.adaptive_avg_pool2d(picture(items,"exit_hand",device),(4,4)).flatten(1))
    return data


def batch(data,idx):
    return {k:v[idx] for k,v in data.items()}


def transport_losses(logits,y):
    eligible=torch.ones_like(y[:,0],dtype=torch.bool)
    d={}
    for j,k in enumerate(("lift","carry_start","arrival")):
        col=y[:,j]
        d[k]=mean_if_valid(logits[:,j],col,(col>=0)&eligible,"bce")
        eligible=eligible & (col==1)
    return d


def outcome_losses(logits,y):
    return dict(opening=mean_if_valid(logits[:,0],y[:,0],y[:,0]>=0,"bce"),
                seating=mean_if_valid(logits[:,1],y[:,1],(y[:,0]==1)&(y[:,1]>=0),"bce"))


def ordered_support(y):
    return [dict(n=int((col>=0).sum()),positive=int((col==1).sum()),
                 missing=int((col<0).sum()),constant=len(torch.unique(col[col>=0]))<2)
            for col in y.T]


def conditional_metrics(logits,y):
    p=logits.double().sigmoid()
    observed=(y[:,0]==0)|((y[:,0]==1)&(y[:,1]>=0))
    def evaluate(pred,true,mask):
        a,b=pred[mask],true[mask].double()
        if not len(a):
            return None
        return dict(n=len(a),brier=float((a-b).square().mean()),wins=int(b.sum()),mean=float(a.mean()))
    return dict(opening=evaluate(p[:,0],y[:,0],y[:,0]>=0),
          conditional=evaluate(p[:,1],y[:,1],(y[:,0]==1)&(y[:,1]>=0)),
          joint=evaluate(p.prod(-1),y[:,1]==1,observed))


def decorrelate(c,floor=.25):
    a,b=c[:,:4].detach(),c[:,4:]
    def whiten(v):
        return (v-v.mean(0))/v.std(0,unbiased=False).clamp_min(.001)
    cov=(whiten(a).T@whiten(b))/len(a)
    return cov.square().mean()+F.relu(floor-b.std(0,unbiased=False)).mean()


@torch.no_grad()
def relabel(reader,up,*,lift_eligible=True):
    """This is the sole permitted learned B to A interface for the primary fit."""
    check(not reader.training and all(not p.requires_grad for p in reader.parameters()),"Mutable reader")
    check("nest" not in up and "outcome" not in up,"Fixture data in A")
    before=weights_digest(reader)
    validL=up["validL"]&(up["y"][:,0]==1)&lift_eligible
    validA=up["validA"]&(up["y"][:,2]==1)
    codes=[]
    for valid,prefix in ((validL,"L"),(validA,"A")):
        c=up["x0"].new_full((len(valid),8 if reader.extra is not None else 4),float("nan"))
        if valid.any():
            c[valid]=reader(*(up[prefix+k][valid] for k in ("hand","finger","patch")))
        codes.append(c)
    check(before==weights_digest(reader),"Changed reader")
    return dict(reader=before,lift=codes[0],arrival=codes[1],okL=validL,okA=validA)
