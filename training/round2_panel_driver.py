"""Screen the native planner, then conditionally fit and compare supported-action priors."""
import json,time
from .round2 import RUN,DATA
from .motion_prior import fit
from .rollout_panel import panel
def main():
    while not (RUN/"selected.json").exists():time.sleep(5)
    first=panel("native","validation")
    choices=[first]
    if first["success"]<6:
        print("Correction: evaluate a demonstrated-action prior and constrain candidate plans around it.",flush=True)
        fit(DATA,RUN/"prior.npz")
        choices.extend([panel("anchored","validation"),panel("prior","validation")])
    winner=max(choices,key=lambda s:(s["success"],s["picked"],-s["gripper_wall"]-s["cube_wall"],s["mode"]=="anchored"))
    if winner["success"]>=6:
        (RUN/"frozen_policy.json").write_text(json.dumps(dict(mode=winner["mode"],selection="validation strict successes",validation_success=winner["success"])))
        panel(winner["mode"],"test")
    else: print("Validation below pilot target; review trajectories before testing.",flush=True)
if __name__=="__main__":main()
