"""Use the original sensor-only interfaces for execution and independent replay."""
import sys
import numpy as np
from training.fixture_b_zeroshot.common import load_local
from .protocol import FROZEN,GOAL,COMMANDS,require

def original():
    sys.path.insert(0,str(FROZEN))
    try:
        return load_local("pool_a2_original","outputs/full-pool-collection-v2/collect.py")
    finally:
        sys.path.remove(str(FROZEN))


def execute(original,views,q0,step,sense,lift,cfg,command):
    require(command in COMMANDS,"Unknown command")
    loc=original.table_tab_pose(*views,q0)
    grasp=original.execute_breakaway(sense,step,*loc,command,cfg["stroke_mm"],cfg["light_jaw_target_mm"])
    image,q=lift()
    result=dict(lifted=bool(grasp["lifted"]),arrived=False,correction=None,
                axis=loc[1].tolist(),xyz=loc[0].tolist(),stroke=float(grasp["measured_stroke_mm"]))
    if result["lifted"]:
        try:
            corr=original.held_offset((None,image,q))
        except ValueError:
            result["error"]="no lift silhouette"
            return result
        carry=original.execute_carry(sense,step,np.array(GOAL[:2]),np.array([1.,0.]),corr)
        result.update(correction=float(corr),arrived=bool(carry["arrived"]))
    return result
