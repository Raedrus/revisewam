"""Audit train-only fitting, episode isolation, unannotated images and causal replay windows."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .tdmpc2_rgb import DevicePixelReplay, camera_pixels
from .train_pilot import CACHE, ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    source=ROOT/"outputs/task1_pilot_100"
    plan={r["episode_id"]:r for r in json.loads((source/"plan.json").read_text())}
    cache=json.loads((CACHE/"manifest.json").read_text())
    index={r["episode_id"]:r for r in cache["episodes"]}
    assert set(index)==set(plan)
    protocol=json.loads((args.run/"protocol.json").read_text())
    assert hashlib.sha256((CACHE/"manifest.json").read_bytes()).hexdigest()==protocol["source_manifest_sha256"]
    geometries,ids,fingerprints=(defaultdict(set) for _ in range(3))
    lows,highs=[],[]
    read_frames=0
    train_commands={}
    train_positions={}
    for eid,e in index.items():
        trial=plan[eid]
        fold=e["split"]
        assert (e["layout_id"],fold)==(trial["layout_id"],trial["split"])
        geoms=(*trial["cube_offset_xy_m"],*trial["pad_offset_xy_m"],trial["wall_height_m"])
        geometries[geoms].add(fold)
        ids[e["layout_id"]].add(fold)
        with (CACHE/eid/"rgb.npy").open("rb") as stream:
            fingerprints[hashlib.file_digest(stream,"sha256").hexdigest()].add(fold)
        if fold=="test":
            continue  # Test membership/file identity is audited, without evaluating its outcomes.
        raw=source/"episodes"/eid
        stored=np.load(CACHE/eid/"rgb.npy",mmap_mode="r")
        video=cv2.VideoCapture(str(raw/"rgb.mkv"))
        for t in range(len(stored)):
            ok,frame=video.read()
            if not ok: raise ValueError(f"Missing frame {eid}:{t}")
            # Independent full-image check against the original lossless sensors.
            expected=np.concatenate([camera_pixels(frame[:,x:x+640,::-1]) for x in (0,640)])
            if not np.array_equal(expected, stored[t]):
                raise ValueError(f"Input differs from raw camera RGB at {eid}:{t}")
        assert not video.read()[0]
        video.release()
        read_frames+=len(stored)
        if fold=="train":
            rows=[json.loads(line) for line in (raw/"trajectory.jsonl").read_text().splitlines()]
            commands=np.array([r["joint_target_applied"] for r in rows],dtype=np.float32)
            with np.load(CACHE/eid/"labels.npz") as labels:
                assert np.array_equal(commands,labels["action"])
                assert not labels["reward"][:-1].any() and not labels["terminated"][:-1].any()
            train_commands[eid]=commands
            train_positions[eid]=stored
            lows.append(commands[1:].min(axis=0));highs.append(commands[1:].max(axis=0))
    for groups in (geometries,ids,fingerprints):
        assert all(len(splits)==1 for splits in groups.values())
    lower=np.min(lows,axis=0);upper=np.max(highs,axis=0)
    assert np.array_equal(lower,protocol["action_min"]) and np.array_equal(upper,protocol["action_max"])
    assert np.array_equal(lower,cache["train_action_min"]) and np.array_equal(upper,cache["train_action_max"])
    replay=DevicePixelReplay(CACHE,"train",3,3)
    start=0
    class Draws:
        def integers(self,*args,**kwargs): return self.values
    draw=Draws()
    replay.rng=draw
    for eid,actions in train_commands.items():
        n=len(actions)
        begins=np.array([0,n//2,n-4])
        draw.values=start+begins
        obs, normalized, *unused=replay.sample()
        for b,t in enumerate(begins):
            for j in range(4):
                wanted=np.concatenate([train_positions[eid][max(0,t+j-k)] for k in (2,1,0)])
                assert np.array_equal(obs[j,b].cpu().numpy(),wanted)
            target=2*(actions[t+1:t+4]-lower)/(upper-lower)-1
            np.testing.assert_allclose(normalized[:,b].cpu().numpy(),target,atol=1e-6)
        start+=n-3
    report=dict(raw_train_validation_pairs_verified=read_frames,replay_windows_checked=len(train_commands)*3,
                actual_train_episodes=len(replay.entries),train_only_action_scaling="exact match",
                physical_layouts=len(geometries),cross_split_physical_layout_overlap=0,
                cross_split_layout_id_overlap=0,cross_split_identical_full_rgb_episodes=0,
                input_channels="three current/past workspace+wrist RGB pairs only",
                targets="next observation for latent targets; recorded action and post-action sparse reward/termination",
                test_usage="partition and full-file fingerprints only; no test performance evaluation")
    (args.run/"input_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    main()
