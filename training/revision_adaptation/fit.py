"""Fit the sealed G-only alternatives from an anonymous sensor export. No scoring."""
import io,time
import numpy as np
import torch
from training.rack_skills import tip_pose
from training.revision_study.contracts import command
from .guard import no_files
from .adapters import fingerprint,load_frozen,coord,dino,build_bank,estimate
from .protocol import FIT,OUT,GOAL,COMMANDS,read,verify,require,write,publish,hashes


def validate(packet):
    shapes=dict(ws=(3,128,128),wr=(3,128,128),q=(9,),hand=(3,128,128),fingers=(4,2))
    require(set(packet)==set(shapes),"Unknown field")
    for k,shape in shapes.items():
        v=packet[k]
        require(v.shape==(42,*shape) and v.dtype==np.float32 and np.isfinite(v).all(),"Invalid "+k)
        if k in ("ws","wr","hand"):
            require(v.min()>=0 and v.max()<=1,"Not unit RGB")
    for k in ("ws","wr","q"):
        require(np.all(packet[k][24:]==np.repeat(packet[k][24::3],3,axis=0)),"Practice packet changed")


def reject(*args):
    raise ValueError("No scorer during practice or fitting")


def training_features(entry,ws,wr,q,hand,fingers,cmd):
    t=entry.teacher
    tip=torch.tensor(tip_pose(q.numpy())[0],dtype=torch.float32)[None]
    goal=torch.tensor([GOAL])
    action=command(cmd)[None]
    z=t.base.encode_start(ws[None],wr[None],q[None],tip)
    latent=t.base.rollout(z,action,goal)["z_lift"]
    model=entry.models["incumbent"]
    base=model.rollout(ws[None],wr[None],q[None],z,latent,action,goal)["c_arr_hat"][0]
    f=torch.cat([fingers,fingers.sum(2,keepdim=True)],2)
    target=t.reader(hand,f).double().mean(0)
    return coord(entry,ws,wr),target.numpy(),base.double().numpy()


def packet(cmd):
    with np.load(FIT/"packets"/f"{cmd}.npz",allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    validate(arrays)
    return {k:torch.from_numpy(x) for k,x in arrays.items()}


def read_banks():
    result={}
    for s in range(3):
        for c in COMMANDS:
            with np.load(FIT/"models"/f"s{s}_{c}.npz",allow_pickle=False) as z:
                result[s,c]={k:z[k] for k in z.files}
    return result


@torch.no_grad()
def main():
    require(not OUT.exists() and not (FIT/"models").exists(),"No refitting")
    verify(FIT,read(FIT/"input.json"))
    panel,net=load_frozen()
    before=fingerprint(panel,net)
    for e in panel.values():
        for module in e.teacher.head.modules():
            module.register_forward_pre_hook(reject)
    times=time.perf_counter()
    stats=[]
    examples={}
    for cmd in COMMANDS:
        pack=packet(cmd)
        features={s:[] for s in panel}
        keys=[]
        with no_files():
            for i in [*range(24),*range(24,42,3)]:
                ws,wr,q=(pack[k][i] for k in ("ws","wr","q"))
                sl=slice(i,i+(3 if i>=24 else 1))
                keys.append(dino(net,ws,wr))
                for s,e in panel.items():
                    features[s].append(training_features(e,ws,wr,q,pack["hand"][sl],pack["fingers"][sl],cmd))
        for s in panel:
            d=np.stack(keys)
            c,y,g=map(np.stack,zip(*features[s]))
            with no_files():
                bank,metrics,assign=build_bank(d,c,y,g)
                examples[s,cmd]=(torch.tensor(g[-1],dtype=torch.float32),d[-1],c[-1])
                test,_=estimate(bank,*examples[s,cmd])
            buf=io.BytesIO()
            np.savez(buf,**bank)
            publish(FIT/"models"/f"s{s}_{cmd}.npz",buf.getvalue())
            stats.append(dict(seed=s,command=cmd,solves=metrics,assignments=assign,
                         forecast_norm=float(np.linalg.norm(g,axis=1).mean()),
                         target_norm=float(np.linalg.norm(y,axis=1).mean()),
                         practice_variation=float(np.linalg.norm(y[24:]-y[24:].mean(0),axis=1).mean()),
                         example={k:v.tolist() for k,v in test.items()}))
    reloaded=read_banks()
    for row in stats:
        k=row["seed"],row["command"]
        with no_files():
            alt,_=estimate(reloaded[k],*examples[k],alt=True)
        require(row["example"]=={name:v.tolist() for name,v in alt.items()},"Saved endpoint drift")
    require(fingerprint(panel,net)==before,"Changed frozen state")
    write(FIT/"frozen.json",before)
    write(FIT/"fits.json",dict(arms=stats,elapsed_s=time.perf_counter()-times,solves=45,completed_ns=time.time_ns(),
          allocated_bytes=torch.cuda.max_memory_allocated(),artifact_bytes=sum(f.stat().st_size for f in (FIT/"models").glob("*"))))
    write(FIT/"artifacts.json",hashes([FIT/"frozen.json",FIT/"fits.json",*(FIT/"models").glob("*")],FIT))
    print("45 solves, 9 seed-command banks independently read back. Frozen hashes match.")


if __name__=="__main__":
    main()
