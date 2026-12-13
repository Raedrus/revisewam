"""Pinned local ViT weights and deterministic extraction from the production crop."""
import os
from pathlib import Path
import torch
from torch.nn import functional as F
from training.revision_internals.fit import ROOT, require, digest, read, verify, configure
from training.revision_study.receipts import write, publish

OUT = ROOT/"outputs/revision-encoders-20261212-v1"
REPORT = ROOT/"reports/revision-encoders-20261212"
PARENT = ROOT/"reports/revision-internals-20261212"
PREV = ROOT/"outputs/revision-internals-20261212-v1"
BASE = ROOT/"outputs/revision-study-baseline-v1.9-20261212/REVISEWAM_ARCHITECTURE_MASTER.md"
PLAN = ROOT/"plans/revision-encoders.md"
HERE = Path(__file__).resolve().parent
HUB = Path.home()/".cache/torch/hub"
REPO = HUB/"facebookresearch_dinov2_main"
CKPT = HUB/"checkpoints/dinov2_vits14_pretrain.pth"
SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def check_parents():
    require(digest(PLAN)==digest(OUT/"goal.md"),"Plan changed")
    require(digest(PARENT/"SHA256SUMS")=="c6f9c3fcb08063ad2f068530abbc2f6f1600c13ea9da6a03a33dd3b164ee25dc",
            "Parent hash list changed")
    original = (PARENT/"SHA256SUMS").read_text()
    required = original.replace("  REVISEWAM_ARCHITECTURE_MASTER.md\n",f"  {BASE.relative_to(ROOT)}\n")
    require(required==(REPORT/"parent-v1.9.sha256").read_text(),"Parent path mismatch")
    verify(ROOT,{line.split("  ")[1]:line[:64] for line in required.splitlines()})
    verify(ROOT,read(PREV/"fit-plan.json")["sources"])
    verify(PREV,read(PREV/"fit.json"))


def vit(pretrained=True):
    os.environ["XFORMERS_DISABLED"]="1"
    require(digest(CKPT)==SHA,"Unexpected DINO weights")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(69310)
        net = torch.hub.load(str(REPO),"dinov2_vits14",source="local",pretrained=False)
    if pretrained:
        net.load_state_dict(torch.load(CKPT,map_location="cpu",weights_only=True),strict=True)
    return net.eval().requires_grad_(False).cuda()


def tokens_to_grid(tokens):
    require(tokens.ndim==3 and tokens.shape[1:]==(256,384),"Patch layout changed")
    return tokens.transpose(1,2).reshape(-1,384,16,16).contiguous()


@torch.no_grad()
def extract(net,ws):
    require(ws.shape[1:]==(3,128,128) and ws.min()>=0 and ws.max()<=1,"Invalid workspace crop")
    grids,cls = [],[]
    for x in ws.split(16):
        x = F.interpolate(x.cuda(),size=224,mode="bicubic",align_corners=False).clamp(0,1)
        x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        y = net.forward_features(x)
        grids.append(tokens_to_grid(y["x_norm_patchtokens"]).cpu())
        cls.append(y["x_norm_clstoken"].cpu())
    return torch.cat(grids),torch.cat(cls)


@torch.no_grad()
def grids(ws,backbones):
    patches,cls = extract(backbones[0],ws)
    rand,_ = extract(backbones[1],ws)
    return dict(rgb=F.avg_pool2d(ws,8),dino=patches,random=rand,cls=cls,mean=patches.mean((2,3)))
