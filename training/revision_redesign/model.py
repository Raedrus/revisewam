"""Sensor-only heads. No simulator, incumbent, data loader, or visual stem dependency."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(n,h,d):
    return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,d))


def stats(x,floor=.04):
    return x.mean(0),x.std(0,unbiased=False).clamp_min(floor)


def norm(x,pair):
    m,s=pair
    return ((x-m)/s).clamp(-6,6)


class Hand(nn.Module):
    def __init__(self,width,kind="joint"):
        super().__init__()
        self.kind=kind
        self.spatial=nn.Parameter(torch.zeros(16)) if kind in ("joint","wrist") else None
        self.net=mlp(396,16,width)

    def forward(self,image,fingers):
        if image.shape!=(len(fingers),16,384) or fingers.shape[1:]!=(4,3):
            raise ValueError("Expected hand patches and four finger readings")
        view=image.mean(1) if self.spatial is None else (self.spatial.softmax(0)[None,:,None]*image).sum(1)
        if self.kind=="finger":
            view=torch.zeros_like(view)
        if self.kind=="wrist":
            fingers=torch.zeros_like(fingers)
        return self.net(torch.cat((view,fingers.flatten(1)),1))


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.hand=Hand(4)
        self.nest=nn.Sequential(nn.Flatten(),nn.Linear(1152,32),nn.LayerNorm(32))
        self.score=mlp(36,64,1)
        self.code=nn.Linear(4,32)

    def logits(self,c,v):
        return self.score(torch.cat([c,v],1)).flatten()+(self.code(c)*v).sum(1)/32**.5


class Detail(nn.Module):
    def __init__(self,width,kind):
        super().__init__()
        self.hand=Hand(width,kind)
        self.interaction=mlp(32,16,width)

    def term(self,r,v):
        return (self.interaction(v)*r).sum(1)


class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint=mlp(12,16,8)
        self.out=mlp(782,16,2)

    def forward(self,x,cell):
        a=x[:,:6144].reshape(-1,16,384).mean(1)
        b=x[:,6144:12288].reshape(-1,16,384).mean(1)
        return self.out(torch.cat((a,b,self.joint(x[:,12288:]),F.one_hot(cell,6).float()),1))


class Direct(nn.Module):
    """Task score plus optional auxiliary code. Same architecture for all direct controls."""
    def __init__(self):
        super().__init__()
        self.joint=mlp(12,16,8)
        self.trunk=nn.Sequential(nn.Linear(814,9),nn.SiLU(),nn.Linear(9,5))

    def forward(self,x,cell,v):
        crops=x[:,:12288].reshape(-1,2,16,384).mean(2).flatten(1)
        return self.compact(crops,x[:,12288:],cell,v)

    def compact(self,crops,joints,cell,v):
        return self.trunk(torch.cat((crops,self.joint(joints),F.one_hot(cell,6).float(),v),1))


class Calibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(()))
        self.scale=nn.Parameter(torch.zeros(()))

    def forward(self,s):
        return self.scale.clamp(-4,4).exp()*torch.logit(s,eps=1e-6)+self.bias


def features(bank,joint_stats):
    return torch.cat((bank["ws"],bank["wr"],norm(bank["joints"],joint_stats)),1)


def operator(x,cell,q,qcell,lam=.1):
    """For fixed X, O@Y is the exact centered ridge fit, including its intercept."""
    result=x.new_zeros((len(q),len(x)),dtype=torch.float64)
    for k in qcell.unique():
        i=(cell==k).nonzero().flatten()
        j=(qcell==k).nonzero().flatten()
        if len(i)<2:
            raise ValueError("Unsupported command/goal")
        a=x[i].double()
        center=a.mean(0)
        a=a-center
        scale=a.square().sum(1).mean().clamp_min(1e-15)
        kernel=a@a.T/scale
        query=(q[j].double()-center)@a.T/scale
        w=torch.linalg.solve(kernel+lam*torch.eye(len(i),dtype=a.dtype),query.T).T
        result[j[:,None],i]=w-w.mean(1,keepdim=True)+1/len(i)
    return result.to(x.dtype)


def fold_operator(x,cell,folds):
    result=x.new_zeros(len(x),len(x))
    for fold in range(4):
        train=(folds!=fold).nonzero().flatten()
        test=(folds==fold).nonzero().flatten()
        if len(train)!=108 or len(test)!=36:
            raise ValueError("Expected six training and two validation sessions")
        result[test[:,None],train]=operator(x[train],cell[train],x[test],cell[test])
    return result


def compile_map(x,cell,y):
    """Single coordinate frame. No training images or future hands in the export."""
    maps=[]
    for k in range(6):
        i=cell==k
        a=x[i].double()
        t=y[i].detach().double()
        mu=a.mean(0)
        a=a-mu
        scale=a.square().sum(1).mean().clamp_min(1e-15)
        w=a.T@torch.linalg.solve(a@a.T/scale+.1*torch.eye(len(a),dtype=a.dtype),t-t.mean(0))/scale
        maps.append((w,t.mean(0)-mu@w))
    return maps


def predict(maps,x,cell):
    if len(maps)!=6 or cell.shape!=(len(x),) or not ((cell>=0)&(cell<6)).all():
        raise ValueError("Invalid archive lookup")
    return torch.stack([v.double()@maps[k][0]+maps[k][1] for v,k in zip(x,cell.tolist(),strict=True)]).to(x.dtype)


def forecast_loss(mat,y,stop=False):
    target=y.detach()
    forecast=mat@(target if stop else y)
    sd=target.std(0,unbiased=False).clamp_min(.01)
    return ((forecast-target)/sd).square().mean()


def feedback(logit,y):
    """Rows are conditions x repeats x menu. Unknown reviews have label -1."""
    if logit.shape!=y.shape or y.ndim!=3 or y.shape[-1]!=3:
        raise ValueError("Expected aligned menus")
    known=y>=0
    if not known.any():
        raise ValueError("No reviewed attempts")
    task=F.binary_cross_entropy_with_logits(logit,y.clamp_min(0),reduction="none")
    task=((task*known).sum((1,2))/known.sum((1,2)).clamp_min(1)).mean()
    pair=[]
    for i,j in ((0,1),(0,2),(1,2)):
        mask=known[:,:,i]&known[:,:,j]
        diff=y[:,:,i]-y[:,:,j]
        w=((diff>0)&mask).sum(1)
        d=((diff!=0)&mask).sum(1)
        margin=((logit[:,:,i]-logit[:,:,j])*mask).sum(1)/mask.sum(1).clamp_min(1)
        term=F.binary_cross_entropy_with_logits(margin,(w+1)/(d+2),reduction="none")
        pair.append(term*d/(d+2))
    return task,torch.stack(pair).mean()
