"""Independent replay of decision inputs and frozen controls from sensor streams."""
import csv
import io
import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import cv2
import numpy as np
import torch
from training.fixture_b_zeroshot.common import load_local
from training.rack_skills import localize_rack_scene,execute_place
from training.revision_discovery.data import checked_save
from training.revision_stage2.predict import load_panel
from .sensors import start,infer
from .study import BASE, REPORT, Sliding, read, verify, require, COMMANDS


def camera(path):
    return cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)


@contextmanager
def no_files():
    """Catch accidental path-based dependencies in our Python decision path."""
    with ExitStack() as stack:
        for name in ("builtins.open","io.open","os.open","cv2.imread","numpy.load","torch.load"):
            stack.enter_context(patch(name,side_effect=AssertionError("Unexpected read via "+name)))
        yield


def replay_place(ws,wr,q0,lift,q_lift,held_offset,history):
    loc=localize_rack_scene(ws,wr,q0)
    correction=held_offset((None,lift,q_lift))
    targets=[]
    def sense():
        return None,None,history[len(targets)]
    def step(cmd):
        targets.append(cmd.copy())
    result=execute_place(sense,step,loc["nest_xy"],loc["rack_axis"],correction)
    return loc,correction,np.stack(targets),result["released"]


def audit(phase):
    st=Sliding(phase)
    plan=st.plan()
    st.choices(plan)
    issued=read(st.out/"sensor-decisions.json")
    panel=load_panel()
    models={}
    if phase=="development":
        verify(BASE,read(BASE/"fit.json"))
        models={s:torch.load(BASE/f"models/seed-{s}-full.pt",map_location="cpu",weights_only=True) for s in panel}
    offset=load_local("sliding_visual_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    results=[]
    for job in plan["scenes"]:
        sid=job["scene_id"]
        folder=st.start(job)
        with np.load(folder/"encoders.npz",allow_pickle=False) as stream:
            q=stream["q_start"]
        ws,wr=[camera(folder/f"start-{v}.png") for v in ("workspace","wrist")]
        with no_files():
            obs=start(ws,wr,q)
            scores=infer(panel,obs,models)
        require(scores==issued[sid],"Raw decision mismatch")
        for cmd in COMMANDS:
            tid=job["branches"][str(cmd)]
            sensor=st.out/"audit/instrumentation"/tid
            trial=st.out/"trials"/tid
            record=read(sensor/"trace.json")
            verify(sensor,record["files"])
            if record["place"] is None:
                results.append([sid,tid,cmd,True,0,None,None])
                continue
            images=[camera(sensor/f"reset-{v}.png") for v in ("workspace","wrist")]
            lift=camera(trial/"lift-wrist.png")
            with np.load(sensor/"sensors.npz",allow_pickle=False) as a,np.load(trial/"encoders.npz",allow_pickle=False) as b:
                q0,history,targets,q_lift=a["q_reset"],a["q_place"],a["targets"],b["q_lift"]
            with no_files():
                loc,delta,actual,released=replay_place(*images,q0,lift,q_lift,offset,history)
            saved=record["place"]
            require(np.array_equal(loc["nest_xy"],saved["nest_xy"]) and
                    np.array_equal(loc["rack_axis"],saved["rack_axis"]) and delta==saved["grasp_mm"],
                    "Visual controller input differs")
            require(actual.shape==targets.shape and np.array_equal(actual,targets) and released==saved["released"],
                    "Reconstructed PLACE differs")
            results.append([sid,tid,cmd,True,len(actual),float(np.abs(actual-targets).max()),released])
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(["scene","trial","command","sensor_scores_exact","place_steps","max_error","release"])
    writer.writerows(results)
    checked_save(REPORT/f"sensor-{phase}.csv",buf.getvalue().encode())
    print(phase,len(issued),"pre-pickup starts and",sum(r[4] for r in results),"PLACE targets reproduced")


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    audit(sys.argv[1])
