"""Check the round-2 inputs at the replay interface and camera source."""
import hashlib
import json

import cv2
import numpy as np
import torch

from .round2 import CACHE, CAP, DATA, RUN, Replay
from .tdmpc2_rgb import camera_pixels


def main():
    meta = json.loads((CACHE / "manifest.json").read_text())
    checked_frames = 0
    windows = 0
    for split in ("train", "validation"):
        entries = [e for e in meta["episodes"] if e["split"] == split]
        replay = Replay(split, 3, 1)
        for index, entry in enumerate(entries):
            eid = entry["episode_id"]
            n = entry["frames"]
            raw = DATA / "episodes" / eid
            source = [json.loads(line) for line in (raw / "trajectory.jsonl").read_text().splitlines()]
            starts = replay.frame_start[index].expand(3)
            ticks = [0, n // 2, n - 4]
            packed, actions, rewards, ends, _ = replay.batch(starts, starts + torch.tensor(ticks, device=starts.device))
            cached = np.load(CACHE / eid / "rgb.npy", mmap_mode="r")
            video = cv2.VideoCapture(str(raw / "rgb.mkv"))
            try:
                for t in ticks:
                    video.set(cv2.CAP_PROP_POS_FRAMES, t)
                    ok, frame = video.read()
                    assert ok
                    original = np.concatenate([camera_pixels(frame[:, x:x+640, ::-1]) for x in (0, 640)])
                    np.testing.assert_array_equal(cached[t], original)
                    checked_frames += 1
            finally:
                video.release()
            for b, t in enumerate(ticks):
                windows += 1
                for k in range(4):
                    target = source[t+k]
                    expected = np.stack([cached[max(0, t+k+j)] for j in (-2, -1, 0)])
                    observed = packed[k, b].cpu().numpy()
                    np.testing.assert_array_equal(observed[:-9], expected.reshape(-1))
                    np.testing.assert_allclose(observed[-9:], np.array(target["joint_pos"])/([3.]*7+[.04]*2), atol=2e-7)
                    if k:
                        prev = np.array(source[t+k-1]["joint_pos"])
                        applied = np.array(target["joint_target_applied"])
                        action = actions[k-1, b].cpu().numpy()
                        np.testing.assert_allclose(prev[:7]+CAP*action[:7], applied[:7], atol=4e-7)
                        np.testing.assert_allclose(applied[-2:], 0.04 if action[7]>=0 else 0.0, atol=1e-7)
                        if t+k < n-1:
                            assert rewards[k-1,b].item() == ends[k-1,b].item() == 0.
        del replay
    report = dict(source_rgb_pairs_checked=checked_frames, causal_windows_checked=windows,
                  folds=["train", "validation"], pairs_per_episode=3, real_time_inputs=["workspace RGB", "wrist RGB", "nine measured joint positions"],
                  manifest_sha256=hashlib.sha256((CACHE/"manifest.json").read_bytes()).hexdigest())
    (RUN/"input_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
