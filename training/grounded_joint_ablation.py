"""Development-only intervention: replace the wrist/joint hold estimate by its training prevalence."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/grasp_grounded_round5"
def main():
    from .online_pickup import sha,write
    from .grounded_joint_eval import DEFAULT
    fit=json.loads((OUT/"fit.json").read_text())
    prior=fit["retention_positive"]/fit["feedback_training_frames"]
    tag="fixed_hold_probability"
    dest=OUT/"evaluation"/tag/"native/dev"
    dest.mkdir(parents=True,exist_ok=True)
    rec=dict(model=json.loads((OUT/"runs/v1/model.json").read_text()),hold_probability=prior,source=sha(Path(__file__)))
    if len(sys.argv)==1:
        for i in range(6):
            layout=f"dev_{i+1:02}"
            if not (dest/layout/"result.json").exists():
                with (dest/f"{layout}.log").open("a") as f:
                    subprocess.run([sys.executable,"-u","-m","training.grounded_joint_ablation",str(i)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
            result=json.loads((dest/layout/"result.json").read_text())
            assert result["freeze"]==rec
            print(layout,result["score"],flush=True)
        return
    import torch
    from . import grasp_eval as ev
    from .grounded_joint_model import BASE,GroundedJointPolicy
    class FixedHold(GroundedJointPolicy):
        def score(self,z,actions,task):
            self.pheld=prior
            return super().score(z,actions,task)
    def factory(*unused):
        torch.manual_seed(ev.POLICY_SEED)
        return FixedHold(DEFAULT)
    cfg=json.loads((OUT/"protocol.json").read_text())["layouts"]["dev"][int(sys.argv[1])]
    args=SimpleNamespace(run=tag,mode="native",split="dev",checkpoint=BASE)
    with patch.object(ev,"OUT",OUT/"evaluation"),patch.object(ev,"make_policy",factory):
        ev.run_one(args,cfg,rec)

if __name__=="__main__":
    if len(sys.argv)==1:main()
    else:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True).app
        try:main()
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(1)
        app.close(wait_for_replicator=False,skip_cleanup=True)
