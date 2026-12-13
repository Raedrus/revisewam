"""Reconstruct motion inputs and check the instrumented controller commands."""
import numpy as np
from training.fixture_b_zeroshot.common import load_local
from training.revision_sliding.audit import camera,no_files,replay_place
from .study import OUT,Forecast,read,verify,require,COMMANDS
from .archive import save


def audit():
    study=Forecast()
    plan=study.plan()
    study.choices(plan)
    verify(OUT,read(OUT/"evaluated.sha256.json"))
    offset=load_local("forecast_visual_offset","outputs/mini-pilot-v2/held_offset.py").held_offset
    evidence=[]
    for j in plan["scenes"]:
        for h in COMMANDS:
            tid=j["branches"][str(h)]
            sensor=OUT/"audit/instrumentation"/tid
            trial=OUT/"trials"/tid
            trace=read(sensor/"trace.json")
            verify(sensor,trace["files"])
            row=dict(scene=j["scene_id"],trial=tid,cmd=h,steps=0,error=None)
            if trace["place"] is not None:
                images=[camera(sensor/f"reset-{key}.png") for key in ("workspace","wrist")]
                lift=camera(trial/"lift-wrist.png")
                with np.load(sensor/"sensors.npz",allow_pickle=False) as a,np.load(trial/"encoders.npz",allow_pickle=False) as b:
                    q0,history,targets,ql=a["q_reset"],a["q_place"],a["targets"],b["q_lift"]
                with no_files():
                    loc,delta,actual,released=replay_place(*images,q0,lift,ql,offset,history)
                saved=trace["place"]
                require(np.array_equal(loc["nest_xy"],saved["nest_xy"]) and
                        np.array_equal(loc["rack_axis"],saved["rack_axis"]) and delta==saved["grasp_mm"] and
                        np.array_equal(actual,targets) and released==saved["released"],"Controller mismatch")
                row.update(steps=len(actual),error=float(np.abs(actual-targets).max()))
            evidence.append(row)
    save("sensors",evidence)
    print(len(evidence),"branches",sum(r["steps"] for r in evidence),"targets")


if __name__=="__main__":
    audit()
