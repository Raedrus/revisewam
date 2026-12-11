"""Collect and index the 100-episode Task 1 pilot, resuming completed episodes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import random
import signal
import subprocess

from .wrist_mount import DEFAULT_WRIST, LEGACY_WRIST, WRIST_MOUNTS

ROOT = Path(__file__).resolve().parents[1]


def plan_trials():
    rng = random.Random(20261201)
    def offsets(m):
        return [round(rng.uniform(-m, m), 5) for _ in range(2)]
    def splits(count):
        folds = ["train"] * (count * 8 // 10) + ["validation"] * (count // 10) + ["test"] * (count // 10)
        rng.shuffle(folds)
        return folds
    demos, challenges = [], []
    for i, fold in enumerate(splits(60)):
        demos.append(dict(layout_id=f"demo_{i+1:02}", split=fold, cohort="demonstration",
                          cube_offset_xy_m=offsets(.03), pad_offset_xy_m=offsets(.03),
                          wall_height_m=round(rng.uniform(.08,.14),4), grasp_offset_y_m=0.,
                          carry_height_m=round(rng.uniform(.31,.34),4), place_offset_xy_m=offsets(.003)))
    for i, fold in enumerate(splits(10)):
        # The same layout, target and pick are replayed for the two candidate carry paths.
        height = (.140, .083, .135, .089, .129, .097, .138, .085, .122, .103)[i]
        shared = dict(layout_id=f"probe_{i+1:02}", split=fold, cohort="consequence",
                      cube_offset_xy_m=offsets(.03), pad_offset_xy_m=offsets(.03),
                      wall_height_m=height, place_offset_xy_m=offsets(.003))
        off = round(rng.uniform(.007,.010),4) * (-1 if i % 2 else 1)
        group = []
        for grasp, dy in (("center",0.), ("offset",off)):
            for route, z in (("high",.32), ("low", .20 if i in (0,2,6) else .22)):
                group.append(dict(shared, grasp_condition=grasp, route=route, grasp_offset_y_m=dy, carry_height_m=z))
        challenges.append(group)
    ordered = demos[:2] + challenges[0] + challenges[1] + demos[2:10]
    for i in range(2,10):
        ordered.extend(challenges[i])
        ordered.extend(demos[10+(i-2)*6:10+(i-1)*6])
    ordered.extend(demos[58:])
    assert len(ordered) == 100
    return [dict(episode_id=f"episode_{i:03}", **config) for i,config in enumerate(ordered,1)]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def validate(directory, trial):
    episode = json.loads((directory/"episode.json").read_text())
    rows = [json.loads(row) for row in (directory/"trajectory.jsonl").read_text().splitlines()]
    if (episode["trial"] != trial or episode["frames"] != len(rows) or not rows or
            not all(f["frame"] == i and len(f["contact_substeps"]) == 4 for i,f in enumerate(rows))):
        raise ValueError(f"Frame or trial mismatch in {directory}")
    for video in ("rgb.mkv", "episode.mp4"):
        if (directory/video).stat().st_size < 1000:
            raise ValueError(f"Invalid {video} in {directory}")
    for key, label in (("skills","skill"),("phases","phase")):
        last = -1
        for seg in episode[key]:
            start, end = seg["first_frame"],seg["last_frame"]
            expected = seg[label if key == "skills" else "name"]
            if start != last+1 or end < start or not all(f[label]==expected for f in rows[start:end+1]):
                raise ValueError(f"{label} coverage error in {directory}")
            last = end
        if last != len(rows)-1:
            raise ValueError(f"Incomplete {label} coverage in {directory}")
    result = episode["result"]
    if not any(m & 8 for f in rows[:15] for m in f["contact_substeps"]):
        raise ValueError(f"Cube/table contact reporter failed in {directory}")
    entry = {k:trial[k] for k in ("episode_id","layout_id","split","cohort")}
    return dict(entry, path=f"episodes/{directory.name}", frames=len(rows), skills=episode["skills"], result=result)


def collect_one(root, trial):
    eid = trial["episode_id"]
    config = root/"configs"/(eid+".json")
    dest = root/"episodes"/eid
    write_json(config,trial)
    if not dest.exists():
        for attempt in range(1, 4):
            with (root/"logs"/(eid+".log")).open("a") as log:
                print(f"Capture process attempt {attempt}", file=log, flush=True)
                with subprocess.Popen([str(ROOT/"run_scene.sh"),"--record",str(dest),"--trial-file",str(config)],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as process:
                    try:
                        code = process.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        code = -1
                        print("Capture process timed out", file=log)
            if dest.exists():
                break
            if attempt == 3:
                raise RuntimeError(f"{eid} did not publish after {attempt} process attempts (status {code})")
    return validate(dest, trial)


def publish_indexes(root, index, plan_size):
    index.sort(key=lambda row: row["episode_id"])
    write_json(root/"index.json",index)
    counts = {key:dict(Counter(row[key] for row in index)) for key in ("split","cohort")}
    summary = dict(episodes=len(index), planned=plan_size, frames=sum(row["frames"] for row in index),
                   **counts, successes=sum(row["result"]["success"] for row in index),
                   cube_wall=sum(row["result"]["cube_wall_contact"] for row in index),
                   gripper_wall=sum(row["result"]["gripper_wall_contact"] for row in index))
    write_json(root/"summary.json",summary)
    tmp = root/"segments.csv.tmp"
    with tmp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["episode_id","layout_id","split","cohort","skill","first_frame","last_frame",
                         "skill_success","use_for_behavior_cloning","episode_path"])
        for r in index:
            for seg in r["skills"]:
                writer.writerow([r["episode_id"],r["layout_id"],r["split"],r["cohort"],seg["skill"],
                                 seg["first_frame"],seg["last_frame"],seg["success"],seg["use_for_behavior_cloning"],r["path"]])
    tmp.replace(root/"segments.csv")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--wrist-profile", choices=WRIST_MOUNTS,
                        help="Wrist calibration for a new collection; resumptions use the saved plan")
    args = parser.parse_args()
    root = args.destination.resolve()
    for sub in ("episodes", "configs", "logs"):
        (root/sub).mkdir(parents=True,exist_ok=True)
    plan = plan_trials()
    plan_file = root/"plan.json"
    if plan_file.exists():
        saved = json.loads(plan_file.read_text())
        settings = {row.get("wrist_profile", LEGACY_WRIST) for row in saved}
        if len(settings) != 1 or (args.wrist_profile and args.wrist_profile not in settings):
            raise ValueError("Wrist calibration differs from the saved collection")
        if [{k:v for k,v in row.items() if k not in ("wrist_profile","workspace_profile")} for row in saved] != plan:
            raise ValueError("The saved plan differs from this collection configuration")
        plan = saved
    else:
        for row in plan:
            row["workspace_profile"] = "front_oblique"
            row["wrist_profile"] = args.wrist_profile or DEFAULT_WRIST
    write_json(plan_file,plan)
    index = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(collect_one, root, trial) for trial in plan]
        for job in as_completed(jobs):
            entry = job.result()
            index.append(entry)
            print(entry["episode_id"], publish_indexes(root, index, len(plan)), flush=True)


if __name__ == "__main__":
    main()
