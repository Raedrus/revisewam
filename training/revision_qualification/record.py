"""Passive callbacks around the unchanged fixed skills. Only copies measured data."""
import io
from time import time_ns
from unittest.mock import patch

import cv2
import numpy as np

from training.fixture_b_zeroshot import scene_runner as engine
from training.fixture_b_zeroshot.common import seal
from training.revision_study.receipts import digest, publish, write


def traced_branch(runner, job, cmd, start, decision_hash, root):
    tid = job["branches"][str(cmd)]
    folder = root / "audit/instrumentation" / tid
    folder.mkdir(parents=True)
    meta = dict(trial_id=tid, scene_id=job["scene_id"], command_mm=cmd, decision_hash=decision_hash,
                start_ns=time_ns(), place=None, frames=[])
    arrays, history, targets, ticks = {}, [], [], []
    original_place = engine.execute_place
    original_observe = runner.observe

    def observe():
        rgb, q = original_observe()
        frame = len(meta["frames"])
        meta["frames"].append(dict(tick=int(runner.scene.step_index), host_ns=time_ns()))
        if frame == 0:
            arrays["q_reset"] = q.copy()
            for view in ("workspace","wrist"):
                ok, data = cv2.imencode(".png", cv2.cvtColor(rgb[view],cv2.COLOR_RGB2BGR))
                if not ok:
                    raise ValueError("Cannot encode reset")
                publish(folder/f"reset-{view}.png", data.tobytes())
        return rgb, q

    def record_place(sense, step, nest_xy, rack_axis, grasp_mm):
        def sample():
            history.append(sense()[2].copy())
            ticks.append(int(runner.scene.step_index))

        def forward(target):
            targets.append(np.asarray(target).copy())
            step(target)
            sample()

        sample()
        data = original_place(sense, forward, nest_xy, rack_axis, grasp_mm)
        meta["place"] = dict(nest_xy=nest_xy.tolist(), rack_axis=rack_axis.tolist(), grasp_mm=float(grasp_mm),
                             **{k: data[k] for k in ("released","stalled","jammed","min_tip_z_m",
                                                     "xy_deflect_m","gap_at_lowest_m")})
        arrays.update(q_place=np.stack(history), targets=np.stack(targets), ticks=np.array(ticks))
        return data

    with patch.object(runner, "observe", observe), patch.object(engine, "execute_place", record_place):
        runner.execute(cmd, start, decision_hash)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    publish(folder/"sensors.npz", stream.getvalue())
    meta.update(receipt=digest(root/"audit/attempts"/tid/"receipt.json"), end_ns=time_ns(),
                files=seal(folder, ["sensors.npz","reset-workspace.png","reset-wrist.png"]))
    write(folder/"trace.json", meta)
