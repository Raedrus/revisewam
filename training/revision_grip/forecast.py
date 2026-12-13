"""Forecast from public starts, using the frozen old pickup archive only."""
import torch
from torch.nn import functional as F
from training.revision_encoders import features as enc
from training.revision_encoders.evaluate import models, neural, decode, load_start, command, inventory, archive, load_panel
from training.revision_study.contracts import COMMANDS
from training.revision_study.decide import rank


@torch.no_grad()
def issue(study,plan):
    enc.configure("cuda")
    enc.check_parents()
    enc.verify(enc.OUT,enc.read(enc.OUT/"fit.json"))
    protocol = enc.read(enc.OUT/"protocol.json")
    enc.verify(enc.REPO,protocol["repo"])
    train = archive(inventory(),"train")
    enc.require(train.ids==protocol["order"],"Changed archive")
    source = torch.load(enc.OUT/"train.pt",weights_only=True,map_location="cpu")
    net = enc.vit()
    scenes = plan["scenes"]
    states = [load_start(study.start(j),j["carry_goal_pose"],study.start(j)) for j in scenes]
    images = torch.stack([a.ws_pickup for a in states])
    x = dict(rgb=F.avg_pool2d(images,8),dino=enc.extract(net,images)[0])
    keys = [(c,j["side"]) for j in scenes for c in COMMANDS]
    result = {j["scene_id"]:{} for j in scenes}
    for s,entry in load_panel().items():
        t = entry.teacher
        y = t.reader(train.wrist,train.fingers)
        linear = {k:decode(train.keys,keys,source[k].flatten(1),y,v.repeat_interleave(3,0).flatten(1))
                  for k,v in x.items()}
        early = models(s,entry)["dino_early"]
        for i,(j,a) in enumerate(zip(scenes,states,strict=True)):
            ws,wr,q,tip,goal,nest = [b.expand(3,*b.shape) for b in
                (a.ws_pickup,a.wr_start,a.q_start,a.tip_start,a.carry_goal,a.nest_crop)]
            u = torch.stack([command(k) for k in COMMANDS])
            z = t.base.encode_start(ws,wr,q,tip)
            b = t.base.rollout(z,u,goal)
            p = (b["logit_lift"].sigmoid()*b["logit_arr"].sigmoid()).flatten()
            codes = {k:v[i*3:i*3+3] for k,v in linear.items()}
            codes["dino_early"] = early(x["dino"][i:i+1].repeat(3,1,1,1),wr,q,z,b["z_lift"],u,goal)["c_arr_hat"]
            result[j["scene_id"]][str(s)] = {k:rank(COMMANDS,p,t.head(c,nest))|dict(code=c.tolist())
                                              for k,c in codes.items()}
        entry.assert_frozen()
    return result
