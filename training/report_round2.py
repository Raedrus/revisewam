"""Verify rollout artifacts and summarize physical success of the frozen Task 1 policy."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .round2 import DATA, RUN


def read(p):
    return json.loads(p.read_text())


def check(path):
    row = read(path)
    assert row["ticks"] == 600
    trajectory = [json.loads(line) for line in (path.parent / "trajectory.jsonl").read_text().splitlines()]
    assert len(trajectory) == 600 and all(r["frame"] == i for i,r in enumerate(trajectory))
    for field in ("joint_pos", "joint_target_applied", "cube_pos_m", "cube_quat_wxyz", "hand_pos_m"):
        assert np.isfinite([r[field] for r in trajectory]).all()
    result = subprocess.check_output(["ffprobe", "-v","error","-threads","1","-count_frames","-select_streams","v:0",
                                    "-show_entries","stream=width,height,nb_read_frames","-of","csv=p=0",str(path.parent/"video.mp4")],text=True).strip()
    assert result == "1280,480,600", (path, result)
    return row


def main():
    selected = read(RUN/"selected.json")
    frozen = read(RUN/"confirmation_freeze.json")
    assert selected["sha256"] == hashlib.sha256((RUN / selected["checkpoint"]).read_bytes()).hexdigest()
    assert hashlib.sha256((RUN/"prior.npz").read_bytes()).hexdigest() == frozen["sha256"]["prior.npz"]
    with np.load(RUN/"prior.npz") as f:
        prior_ids = list(f["episode_ids"])
    clean_ids = {e["episode_id"] for e in read(DATA/"index.json") if e["split"]=="train" and e["cohort"]=="demonstration" and e["result"]["success"]}
    assert set(prior_ids)==clean_ids
    keys = ("layouts","picked","carried_across","placed","success","cube_wall","gripper_wall")
    rows = []
    panels = {}
    for path in sorted(RUN.glob("*/*/summary.json")):
        raw = read(path)
        with ThreadPoolExecutor(max_workers=3) as pool:
            checked = list(pool.map(check,sorted(path.parent.glob("*/result.json"))))
        assert sorted(r["layout"] for r in checked) == sorted(r["layout"] for r in raw["individual"])
        assert all(r["checkpoint"]==selected["sha256"] for r in checked)
        for key in keys[1:]:
            assert sum(r["result"][key] for r in checked) == raw[key]
        panels[(raw["mode"],raw["split"])] = {r["layout"]:r for r in checked}
        rows.append({k:raw[k] for k in ("mode","split",*keys)})
    anchored = panels["anchored","confirmation"]
    prior = panels["prior","confirmation"]
    assert set(anchored) == set(prior) and len(anchored)==24
    pairs = [(a,anchored[a]["result"]["success"],prior[a]["result"]["success"]) for a in sorted(anchored)]
    assert all(anchored[a]["seed"]==prior[a]["seed"] for a in anchored)
    paired = dict(both=sum(x and y for _,x,y in pairs), neither=sum(not x and not y for _,x,y in pairs),
                  anchored_only=[a for a,x,y in pairs if x and not y],prior_only=[a for a,x,y in pairs if y and not x])
    report = dict(checkpoint=selected["checkpoint"],frozen_policy=frozen["mode"],panels=rows,paired_confirmation=paired,
                  prior_training_episodes=len(prior_ids),verified_600_frame_rollouts=sum(r["layouts"] for r in rows),
                  decoded_frames=sum(r["layouts"]*600 for r in rows))
    (RUN/"physical_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
