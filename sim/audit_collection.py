"""Independently verify the video/label alignment, held-out layouts, and matched carries."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import time

from .collect import validate, write_json
from .skill_labels import SKILL_BY_PHASE


def video_shape(file):
    text = subprocess.check_output(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(file)],
        stderr=subprocess.STDOUT, text=True)
    return json.loads(text)["streams"][0]


def write_phase_index(root,plan):
    phase_rows = []
    for trial in plan:
        eid = trial["episode_id"]
        path = Path("episodes") / eid
        meta = json.loads((root/path/"episode.json").read_text())
        eligible = {s["skill"]:s["use_for_behavior_cloning"] for s in meta["skills"]}
        for phase in meta["phases"]:
            skill = SKILL_BY_PHASE[phase["name"]]
            phase_rows.append((eid, trial["layout_id"], trial["split"], trial["cohort"], skill, phase["name"],
                               phase["first_frame"], phase["last_frame"], eligible[skill], str(path)))
    with (root/"phases.csv.tmp").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode_id","layout_id","split","cohort","skill","phase","first_frame","last_frame",
                         "parent_skill_bc_eligible","episode_path"])
        writer.writerows(phase_rows)
    (root/"phases.csv.tmp").replace(root/"phases.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--follow", action="store_true", help="Verify completed episodes as the collector publishes them")
    args = parser.parse_args()
    root = args.destination
    plan = json.loads((root/"plan.json").read_text())
    groups, paired = defaultdict(set), defaultdict(dict)
    skills, phases, contacts, splits, bc_train, cohort_success = (Counter() for _ in range(6))
    nframes = 0
    for trial in plan:
        eid = trial["episode_id"]
        directory = root/"episodes"/eid
        while args.follow and not directory.exists():
            time.sleep(2)
        entry = validate(directory, trial)
        rows = [json.loads(l) for l in (directory/"trajectory.jsonl").read_text().splitlines()]
        meta = json.loads((directory/"episode.json").read_text())
        groups[trial["layout_id"]].add(trial["split"])
        splits[trial["split"]] += 1
        width,height = meta["per_view_wh"]
        for video,w,h in (("rgb.mkv", width*2, height), ("episode.mp4", width*2, height+48)):
            stream = video_shape(directory/video)
            assert (stream["width"],stream["height"],int(stream["nb_read_frames"]),stream["r_frame_rate"]) == (w,h,len(rows),"30/1"), eid
        assert all(f["sim_step"] == rows[0]["sim_step"]+i and abs(f["time_s"]-i/30)<1e-7 and
                   len(f["joint_target_applied"]) == len(f["joint_pos"]) == 9 and
                   all(isinstance(m,int) and 0<=m<32 for m in f["contact_substeps"]) for i,f in enumerate(rows)), eid
        flags = [m for f in rows for m in f["contact_substeps"]]
        result = entry["result"]
        assert bool(any(m&1 for m in flags)) == result["cube_wall_contact"]
        assert bool(any(m&2 for m in flags)) == result["gripper_wall_contact"]
        contacts[(result["cube_wall_contact"],result["gripper_wall_contact"])] += 1
        cohort_success[(trial["cohort"],result["success"])] += 1
        nframes += len(rows)
        phases.update(p["name"] for p in meta["phases"])
        skills.update(s["skill"] for s in entry["skills"])
        if trial["split"] == "train":
            bc_train.update(s["skill"] for s in entry["skills"] if s["use_for_behavior_cloning"])
        if trial["cohort"] == "consequence":
            lift = [f for f in rows if f["phase"]=="Lift"]
            if lift:
                f=lift[-1]
                paired[(trial["layout_id"],trial["grasp_condition"])][trial["route"]] = {
                    "cube":f["cube_pos_m"],"joints":f["joint_pos"],"held":f["cube_held"]}
    assert len(groups)==70 and all(len(folds)==1 for folds in groups.values())
    assert splits == {"train":80,"validation":10,"test":10}
    cube_deltas, joint_deltas = [], []
    for routes in paired.values():
        if "high" in routes and "low" in routes:
            a,b=routes["high"],routes["low"]
            cube_deltas.append(sum((x-y)**2 for x,y in zip(a["cube"],b["cube"]))**.5)
            joint_deltas.append(max(abs(x-y) for x,y in zip(a["joints"],b["joints"])))
    report = {"verified_episodes":len(plan),"decoded_videos":len(plan)*2,"aligned_frame_pairs":nframes,
              "unique_layouts":len(groups),"split":dict(splits),"skills":dict(skills),"phases":dict(phases),
              "bc_eligible_training_segments":dict(bc_train), "cohort_outcomes":{f"{c}_{s}":v for (c,s),v in cohort_success.items()},
              "contact_cases":{"neither":contacts[False,False],"cube_only":contacts[True,False],
                               "gripper_only":contacts[False,True],"both":contacts[True,True]},
              "matched_lift_pairs":len(cube_deltas),"max_paired_lift_cube_delta_m":max(cube_deltas,default=None),
              "max_paired_lift_joint_delta_native_units":max(joint_deltas,default=None)}
    write_json(root/"audit.json",report)
    write_phase_index(root,plan)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
