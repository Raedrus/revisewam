"""Exercise the deployed first-action path with recorded sensors and contradictory annotations."""
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import eval_round2, rerender_pilot, round2


class FirstAction(Exception):
    def __init__(self, target):
        self.target = target.detach().cpu().tolist()


class ResetObservation:
    def __init__(self, obs):
        self.obs = obs
        self.observed = False
        self.robot = SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(1,9)))
        self.sim = SimpleNamespace(render=lambda: None)

    def observe(self):
        self.observed = True
        return self.obs

    def step(self, target):
        if self.observed:
            raise FirstAction(target)


def main():
    run = round2.RUN
    frozen = json.loads((run/"confirmation_freeze.json").read_text())
    trials = json.loads((round2.DATA/"plan.json").read_text())
    validation = {}
    for t in trials:
        if t["split"]=="validation":
            validation.setdefault(t["layout_id"],t)
    selected = json.loads((run/"selected.json").read_text())
    rows = []
    scene_module = ModuleType("sim.scene")
    scene_module.CUBE_SIDE, scene_module.PAD_SIZE, scene_module.GOAL_SIDE = .05, None, .07
    math_module = ModuleType("isaaclab.utils.math")
    math_module.quat_apply_inverse = None  # The physics scorer runs after the requested action.
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name in ("selected.json","prior.npz",selected["checkpoint"]):
            (scratch/name).symlink_to(run/name)
        with patch.object(round2,"RUN",scratch), patch.object(rerender_pilot,"apply_rig",lambda s:None), patch.dict(sys.modules,{"sim.scene":scene_module,"isaaclab.utils.math":math_module}):
            for i,(layout,t) in enumerate(validation.items()):
                raw = round2.DATA/"episodes"/t["episode_id"]
                cap = cv2.VideoCapture(str(raw/"rgb.mkv"));ok,bgr=cap.read();cap.release()
                assert ok
                rgb = bgr[:,:,::-1].copy()
                with (raw/"trajectory.jsonl").open() as f:
                    q = json.loads(next(f))["joint_pos"]
                obs = dict(rgb=dict(workspace=rgb[:,:640],wrist=rgb[:,640:]),joint_positions=q)
                poisoned = {**obs, "cube_pos_m":[1000.]*3,"success":True,"contact_substeps":[31]*4,"phase":"Release","skill":"place","future_action":[-1.]*9}
                results = []
                for reading in (obs,poisoned):
                    scene_module.CarryScene = lambda **kw: ResetObservation(reading)
                    args = SimpleNamespace(layout=layout, fold="validation", mode=frozen["mode"], seed=101+i)
                    try:
                        eval_round2.run(args)
                    except FirstAction as action:
                        results.append(action.target)
                assert len(results)==2
                diff = float(np.max(np.abs(np.array(results[0])-np.array(results[1]))))
                assert diff == 0
                rows.append(dict(layout=layout,seed=101+i,max_abs_action_change=diff))
    report = dict(mode=frozen["mode"],scope="first deployed action, recorded validation camera/encoder inputs, fixed planner seed", results=rows)
    (run/"annotation_invariance.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
