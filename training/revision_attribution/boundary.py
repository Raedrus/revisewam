"""Detached RGB and joint replay of pre-pickup choices and retrospective diagnostics."""
import cv2
import numpy as np
import torch
from training.revision_stage2.predict import load_panel
from training.revision_sliding.audit import no_files,camera
from training.revision_sliding.sensors import start
from training.revision_isolation.boundary import crop
from training.revision_study.contracts import WRIST_HAND_CROP_FRAC
from .protocol import OUT,REPORT,ROOT,checked,read,require,verify,COMMANDS
from .sensors import store,table


def sensor_packet(path):
    with np.load(path/"encoders.npz",allow_pickle=False) as z:
        q=z["q_start"].copy()
    views=[camera(path/f"start-{k}.png") for k in ("workspace","wrist")]
    with no_files():
        return start(*views,q)


def hand_packet(path):
    with np.load(path/"encoders.npz",allow_pickle=False) as z:
        f=z["q_arrival_hist"][-4:,7:9].copy()
    return crop(path/"arrival-wrist.png",WRIST_HAND_CROP_FRAC),torch.from_numpy(
        np.column_stack((f,f[:,0]+f[:,1])))


def check_start(entry,packet):
    t=entry.teacher
    ws,wr,q,tip,goal=(a.expand(3,*a.shape) for a in (
        packet.ws_pickup,packet.wr_start,packet.q_start,packet.tip_start,packet.carry_goal))
    cmd=torch.tensor([[-12.],[12.],[32.]])/32
    z=t.base.encode_start(ws,wr,q,tip)
    b=t.base.rollout(z,cmd,goal)
    w=b["logit_lift"].flatten().sigmoid()*b["logit_arr"].flatten().sigmoid()
    model=entry.models["incumbent"]
    init=model.init_grip(ws,wr,q)
    latent,_=model.step_grasp(init,z,cmd)
    code=model.step_carry(latent,b["z_lift"],goal)
    return code,w


def check_scores(entry,packet,code,w,ref):
    # Decompose Q explicitly. Exclude all command and condition metadata from the head.
    head=entry.teacher.head
    v=head.fixture(packet.nest_crop.expand(3,-1,-1,-1))
    logits=head.scorer(code,v).flatten()
    scores=logits.sigmoid()*w
    for k,y in (("transport",w),("code",code),("logits",logits),("weighted",scores)):
        require(y.tolist()==ref[k],"Forward drift "+k)
    require(COMMANDS[int(scores.argmax())]==ref["choices"]["weighted"],"Pick mismatch")


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spec=checked()
    verify(ROOT,read(OUT/"measurements.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    ranks=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    panel=load_panel()
    n=m=0
    data=[]
    for j in reversed(spec["scenes"]):
        sid=j["scene_id"]
        packet=sensor_packet(OUT/"starts"/sid)
        for k,e in panel.items():
            ref=ranks[sid]["details"][str(k)]
            with no_files():
                code,w=check_start(e,packet)
                check_scores(e,packet,code,w,ref)
            n+=1
            for rep in reversed(range(3)):
                sub=swaps[sid][rep]
                if sub is None:
                    continue
                result=sub[str(k)]
                trials={x["command"]:x["trial"] for x in j["jobs"] if x["rep"]==rep}
                hands=[hand_packet(OUT/"trials"/trials[c]) for c in COMMANDS]
                with no_files():
                    observed=e.teacher.reader(*(torch.stack(seq) for seq in zip(*hands)))
                    check_scores(e,packet,observed,w,result)
                m+=1
                for i,c in enumerate(COMMANDS):
                    data.append(dict(scene=sid,rep=rep,seed=k,command=c,
                        transport=ref["transport"][i],predicted=ref["weighted"][i],observed=result["weighted"][i],
                        pred_choice=ref["choices"]["weighted"],sub_choice=result["choices"]["weighted"],
                        code_error=float(torch.linalg.norm(code[i]-observed[i]))))
    for e in panel.values():
        e.assert_frozen()
    report=dict(original_menus=n,original_scores=3*n,retrospective_menus=m,retrospective_scores=3*m,
                exact=True,seed_digests=[e.teacher.digest for e in panel.values()])
    if data:
        table("score-replay.csv",data)
    store(REPORT/"boundary.json",report)
    print(report)


if __name__=="__main__":
    main()
