"""Read and seal camera/joint diagnostics before opening any terminal results."""
import csv,io,json,sys,time
import cv2
import numpy as np
import torch
from training.fixture_b_zeroshot.common import load_local
from training.revision_sliding.audit import camera,no_files,replay_place
from training.revision_sliding.sensors import start
from training.rack_skills import execute_carry
from training.revision_io_timing.sensors import scene
from training.revision_stage2.predict import load_panel,_score_seed,_arrival
from training.revision_study.decide import rank as score_menu
from training.rack_skills import localize_rack_scene,finger_gap_m
from training.revision_discovery.data import checked_save
from .protocol import (ROOT,OUT,HERE,REPORT,COMMANDS,require,checked,hashes,
                       verify,read,digest)


def table(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/name,buf.getvalue().encode())


def store(file,obj):
    checked_save(file,(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())


def delta(a,b):
    d=a["tab_xyz"]-b["tab_xyz"]
    return dict(tab_xy_mm=float(np.linalg.norm(d[:2])*1000),
                tab_xyz_mm=float(np.linalg.norm(d)*1000),
                nest_xy_mm=float(np.linalg.norm(a["nest_xy"]-b["nest_xy"])*1000))


def read_images(folder,prefix):
    return [camera(folder/(prefix+k+".png")) for k in ("workspace","wrist")]


def same(a,b):
    return all(np.array_equal(x,y) for x,y in zip(a,b,strict=True))


def transport(folder,loc,q,qlift,qarr,lift,cmd,cfg,grasp,offset,arrived):
    verify(folder,read(folder/"receipt.json"))
    with np.load(folder/"motion.npz",allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    def replay(name,fn,initial,*args):
        hist,targets=data[name+"_q"],data[name+"_targets"]
        require(len(hist)==len(targets)+1 and np.array_equal(hist[0],initial),"Bad servo history")
        i=0
        def sense():
            return None,None,hist[i]
        def step(x):
            nonlocal i
            require(i<len(targets) and np.array_equal(x,targets[i]),"Changed "+name+" target")
            i+=1
        result=fn(sense,step,*args)
        require(i==len(targets),"Incomplete replay")
        return result,hist
    with no_files():
        g,h=replay("grasp",grasp,q,loc["tab_xyz"],loc["tab_axis"],cmd,cfg["stroke_mm"],cfg["light_jaw_target_mm"])
        require(np.array_equal(h[-1],qlift),"Lift joints")
        count=0
        if "carry_q" in data:
            require(g["lifted"],"Unexpected CARRY")
            corr=offset((None,lift,qlift))
            c,j=replay("carry",execute_carry,qlift,loc["nest_xy"],loc["rack_axis"],corr)
            require(c["arrived"]==arrived and np.array_equal(j[-4:],qarr),"Arrival joints")
            count=len(j)-1
        else:
            require(not arrived and np.array_equal(h[-4:],qarr),"Unexpected transport")
    return dict(grasp_steps=len(h)-1,carry_steps=count)


def measure(j,job,views,ref,q,rank,grasp,offset,cfg):
    t=job["trial"]
    folder=OUT/"audit/instrumentation"/t
    live=OUT/"live"/t
    trial=OUT/"trials"/t
    trace=read(folder/"trace.json")
    verify(folder,trace["files"])
    verify(live,read(live/"receipt.json"))
    readback=read(OUT/"audit/attempts"/t/"receipt.json")
    require(trace["receipt"]==digest(OUT/"audit/attempts"/t/"receipt.json"),"Unbound trace")
    for name in ("encoders.npz","lift-wrist.png","arrival-wrist.png"):
        f=f"trials/{t}/{name}"
        verify(OUT,{f:readback["files_sha256"][f]})
    raw=read_images(live,"")
    used=read_images(folder,"reset-")
    require(same(used,views if job["mode"]=="shared" else raw),"Wrong RGB arm")
    with np.load(folder/"sensors.npz") as a,np.load(trial/"encoders.npz") as b:
        require(np.array_equal(q,a["q_reset"]) and np.array_equal(q,b["q_start"]),"Joints changed")
        qlift,qarr=b["q_lift"],b["q_arrival_hist"]
        if trace["place"] is not None:
            history,targets=a["q_place"],a["targets"]
    lift=camera(trial/"lift-wrist.png")
    with no_files():
        loc=localize_rack_scene(*used,q)
        actual=localize_rack_scene(*raw,q)
    counts=transport(OUT/"audit/transport"/t,loc,q,qlift,qarr,lift,job["command"],cfg,grasp,offset,
                     trace["place"] is not None)
    fields=dict(condition=j["reset"]+1,block=j["block"]+1,layout=j["layout"],scene=j["scene_id"],**job,
                live_equal_start=same(raw,views),used_equal_start=same(used,views),
                **delta(loc,ref),**{"live_"+k:v for k,v in delta(actual,ref).items()},
                **{"decision_"+k:float(v) for k,v in scene(ref).items()},
                **{"used_"+k:float(v) for k,v in scene(loc).items()},
                **{"live_"+k:float(v) for k,v in scene(actual).items()},
                **{"choice_"+k:v for k,v in rank["choices"].items()},
                **counts,stop_gap=j["stop_gap_mm"],support=j["support"],
                correction_mm=None,gap_mm=None,place_steps=0)
    if trace["place"] is not None:
        with no_files():
            pos,corr,replayed,released=replay_place(*used,q,lift,qlift,offset,history)
        saved=trace["place"]
        require(np.array_equal(replayed,targets) and released==saved["released"] and corr==saved["grasp_mm"]
                and all(np.array_equal(pos[k],saved[k]) for k in ("rack_axis","nest_xy")),"Control replay")
        fields.update(correction_mm=corr,gap_mm=float(1000*finger_gap_m(history[0])),place_steps=len(targets))
    return fields


def substitute(panel,nest,issued,hands):
    """Retrospective only. No access to trial paths, grades or scene metadata."""
    wrist=torch.stack([h.wrist for h in hands])
    finger=torch.stack([h.fingers for h in hands])
    results={}
    with no_files():
        for s,e in panel.items():
            k=str(s)
            code=e.teacher.reader(wrist,finger)
            logits=e.teacher.head(code,nest.expand(3,*nest.shape))
            weights=torch.tensor(issued[k]["transport"],dtype=torch.float32)
            results[k]=score_menu(COMMANDS,weights,logits)|dict(code=code.tolist())
            require(results[k]["transport"]==issued[k]["transport"],"Transport changed")
    return results


@torch.no_grad()
def run(follow):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m=checked()
    verify(OUT,read(OUT/"decisions.sha256.json"))
    decisions=read(OUT/"decisions.json")["scenes"]
    offset=load_local("shared_rgb_diagnostic_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    grasp=load_local("frozen_breakaway","outputs/mini-pilot-v2/breakaway.py").execute_breakaway
    panel=load_panel()
    swaps={}
    files=[HERE/"sensors.py",OUT/"readback.json",OUT/"decisions.sha256.json"]
    rows=[]
    for j in m["scenes"]:
        sid=j["scene_id"]
        start_dir=OUT/"starts"/sid
        verify(start_dir,read(start_dir/"receipt.json"))
        with np.load(start_dir/"encoders.npz") as enc:
            q=enc["q_start"]
        views=read_images(start_dir,"start-")
        ref=localize_rack_scene(*views,q)
        for job in j["jobs"]:
            t=job["trial"]
            trace=OUT/"audit/instrumentation"/t/"trace.json"
            deadline=time.monotonic()+600
            while follow and not (OUT/"audit/transport"/t/"receipt.json").exists() and time.monotonic()<deadline:
                time.sleep(1)
            rows.append(measure(j,job,views,ref,q,decisions[sid],grasp,offset,m["breakaway"]))
            files.extend([trace,OUT/"audit/transport"/t/"receipt.json",OUT/"live"/t/"receipt.json",OUT/"audit/attempts"/t/"receipt.json"])
        with no_files():
            packet=start(*views,q)
            for k,e in panel.items():
                orig=_score_seed(e,packet)["incumbent"]
                require(all(orig[key]==value for key,value in decisions[sid]["details"][str(k)].items()),
                        "Independent ranking drift")
        swaps[sid]=[]
        for rep in range(3):
            menu=sorted([x for x in rows[-9:] if x["rep"]==rep],key=lambda x:x["command"])
            require(tuple(x["command"] for x in menu)==COMMANDS,"Missing command")
            if not all(x["place_steps"] for x in menu):
                swaps[sid].append(None)
                continue
            hands=[_arrival(OUT/"trials"/x["trial"]) for x in menu]
            swaps[sid].append(substitute(panel,packet.nest_crop,decisions[sid]["details"],hands))
        print("Replayed through condition",j["reset"]+1,flush=True)
    require(len(rows)==m["count"],"Incomplete readback")
    for e in panel.values():
        e.assert_frozen()
    table("sensors.csv",rows)
    store(OUT/"substitutions.json",swaps)
    store(OUT/"measurements.json",hashes(files+[REPORT/"sensors.csv",OUT/"substitutions.json"]))
    print(len(rows),"sensor records",sum(r["place_steps"] for r in rows),"PLACE commands")


if __name__=="__main__":
    run("--follow" in sys.argv)
