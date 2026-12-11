"""Reproduce sample exposure in the selected round-2 fit and inspect grasp support."""
import json
import numpy as np
from .round2 import CACHE, DATA, RUN

def main():
    entries=[e for e in json.loads((CACHE/"manifest.json").read_text())["episodes"] if e["split"]=="train"]
    rng=np.random.default_rng(1)
    horizon=3
    lengths=np.array([e["frames"] for e in entries])
    ends=np.cumsum(lengths-horizon)
    offsets=np.r_[0,ends[:-1]]
    positives=[]
    delays=[]
    picked=0
    no_open=True
    for e in entries:
        raw=DATA/"episodes"/e["episode_id"]
        meta=json.loads((raw/"episode.json").read_text())
        phases={p["name"]:p for p in meta["phases"]}
        picked+=int(meta["result"]["pick_success"])
        with np.load(CACHE/e["episode_id"]/"labels.npz") as f:
            assert not f["reward"][:-1].any()
            positive=f["reward"][-1] == 1
        with np.load(CACHE/e["episode_id"]/"local.npz") as f:
            a=f["action"][:,7]
            for k in ("Grasp","Lift"):
                p=phases[k]
                no_open &= bool((a[p["first_frame"]:p["last_frame"]+1]<0).all())
        positives.append(positive)
        if positive:
            assert phases["Settle"]["last_frame"]==e["frames"]-1
            delays.append(e["frames"]-1-phases["Grasp"]["first_frame"])
    positives=np.array(positives)
    step=json.loads((RUN/"selected.json").read_text())["step"]
    empty=0
    num=0
    for _ in range(step):
        draws=rng.integers(ends[-1],size=256)
        ix=np.searchsorted(ends,draws,side="right")
        terminal=draws-offsets[ix]==lengths[ix]-horizon-1
        count=int((terminal & positives[ix]).sum())
        empty+=int(count==0)
        num+=count
    result=dict(training_episodes=len(entries),picked=picked,all_grasp_and_lift_commands_closed=no_open,
                positive_transitions=int(positives.sum()),total_transitions=int((lengths-1).sum()),
                median_ticks_grasp_to_success_reward=float(np.median(delays)),
                draws_to_selected_update=step,zero_positive_batches=empty,
                positive_targets_by_horizon_index=[0,0,num],total_sampled_reward_targets=step*256*horizon)
    (RUN/"native_diagnosis/replay.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    main()
