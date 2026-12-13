"""Only public commands and the start sensor packet enter v3."""
import torch
from training.revision_study.contracts import COMMANDS,command
from training.revision_study.decide import rank


def predict(entry,packet):
    entry.assert_frozen()
    teacher=entry.teacher
    ws,wr,q,tip,goal,nest=(t.expand(3,*t.shape) for t in (
        packet.ws_pickup,packet.wr_start,packet.q_start,packet.tip_start,packet.carry_goal,packet.nest_crop))
    cmd=torch.stack([command(c) for c in COMMANDS])
    z=teacher.base.encode_start(ws,wr,q,tip)
    base=teacher.base.rollout(z,cmd,goal)
    transport=base["logit_lift"].sigmoid().flatten()*base["logit_arr"].sigmoid().flatten()
    code=entry.models["incumbent"].rollout(ws,wr,q,z,base["z_lift"],cmd,goal)["c_arr_hat"]
    return rank(COMMANDS,transport,teacher.head(code,nest))|dict(code=code.tolist())
