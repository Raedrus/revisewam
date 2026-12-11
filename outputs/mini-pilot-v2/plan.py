"""Freeze the development resets and publish the sensors-only handoff contract."""
import hashlib
import itertools
import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
RNG = random.Random(619872)
OFFSETS = (-12, 12, 32)
GAPS = {"free": None, "stop_close": 0.8, "stop_far": 40.0}
GOALS = {"right": [0.340, 0.115, 0.0], "left": [0.340, -0.115, 0.0]}


def uid(key):
    return hashlib.sha256(f"mini-pilot-v2/619872/{key}".encode()).hexdigest()[:16]


def jitter(x=3.5, y=6.0, yaw=8.0):
    return [round(RNG.uniform(-bound, bound), 3) for bound in (x, y, yaw)]


def setup(pool, side, group, offset, reset, condition="free", lip=None):
    return dict(pool=pool, trial_id=uid((pool, side, group, offset, condition, lip)),
                group=uid((pool, side, group)), side=side, lip=lip, grasp_offset_mm=offset,
                stop_condition=condition, stop_gap_mm=GAPS[condition], reset_jitter=reset,
                carry_goal_pose=GOALS[side])


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def main():
    # Same randomized reset for the three pickup conditions in each contact group.
    contact = [setup("contact_check", "right", i, 12, reset, condition)
               for i, reset in enumerate(([-4.0, 8.0, 10.0], [4.0, -8.0, -10.0], [0.7, 2.8, 4.5]))
               for condition in GAPS]
    RNG.shuffle(contact)
    tray = []
    for side, grasp in itertools.product(GOALS, OFFSETS):
        reset = jitter()
        tray.extend(setup("pool_a_tray", side, grasp, grasp, reset, stop) for stop in GAPS)
    RNG.shuffle(tray)
    rack = []
    for side in GOALS:
        for index, grasp in enumerate((-34, -12, -8, 8, 12, 32)):
            reset = jitter(1.0, 1.5, 2.5)
            rack.extend(setup("pool_b_rack", side, index, grasp, reset, lip=lip) for lip in ("near", "far"))
    RNG.shuffle(rack)
    block = {"contact": contact}
    for side in GOALS:
        block[f"tray-{side}"] = [job for job in tray if job["side"] == side]
        for lip in ("near", "far"):
            block[f"rack-{side}-{lip}"] = [job for job in rack if job["side"] == side and job["lip"] == lip]

    data_a = {
        "model_images": ["start-workspace.png", "start-wrist.png", "lift-wrist.png",
                         "arrival-workspace.png", "arrival-wrist.png"],
        "encoders": {"q_start": [9], "q_lift": [9], "q_arrival_hist": [4, 9],
                     "tip_start": [3], "tip_lift": [3], "tip_arrival": [3]},
        "record_fields": ["trial_id", "session_group", "grasp_offset_mm", "carry_goal_pose",
                          "lifted_encoder", "arrived_encoder"],
    }
    data_b = {
        "model_images": ["prepickup-nest-crop.png", "arrival-wrist.png", "arrival-workspace.png"],
        "encoders": {"q_arrival_hist": [4, 9], "tip_arrival": [3]},
        "record_fields": ["trial_id", "matched_hold_group", "carry_goal_pose", "arrived_encoder"],
        "label_file": "labels.json",
        "scoring_only": ["settled-workspace.png", "settled-outcome.png"],
    }
    freeze = [ROOT/"training/rack_skills.py", OUT/"breakaway.py", OUT/"held_offset.py",
              ROOT/"sim/rack_scene.py", ROOT/"sim/scene.py", ROOT/"sim/cameras.py",
              ROOT/"sim/wrist_mount.py", ROOT/"sim/workspace_mount.py", OUT/"collect.py", OUT/"plan.py"]
    write(OUT/"manifest.json", {
        "schema_version": "mini-pilot-v2",
        "purpose": "Fixture A qualification and disjoint sensor clips for a screening check",
        "skill_sha256": {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in freeze},
        "counts": {"contact_check": 9, "pool_a_tray": 18, "pool_b_rack": 24},
        "capture": {"raw_rgb_wh": [1280, 960], "control_hz": 30, "workspace_profile": "front_high_72",
                    "startup_render_frames": 30, "reset_render_frames": 8,
                    "pickup_stop_visual_pose": "Collider and visual use the same reset command.",
                    "wrist_profile": "symmetric_v2", "outcome_camera_diagnosis_only": True,
                    "outcome_eye_m": {"right": [0.125, 0.39, 0.195], "left": [0.125, -0.39, 0.195]},
                    "outcome_aim_m": {"right": [0.340, 0.115, 0.026], "left": [0.340, -0.115, 0.026]},
                    "nest_crop": {"output_wh": [384, 256], "requested_goal_centered_half_extent_xy_m": [.080, .052],
                                  "world_plane_z_m": .0085, "source": "pre-action workspace RGB",
                                  "sampling": "fixed calibrated perspective transform"}},
        "breakaway": {"stroke_mm": 28., "light_jaw_target_mm": 10.7, "stop_dimensions_mm": [20., 40., 12.],
                      "gaps_mm": GAPS, "stop_alignment": "negative end along prescribed reset tab axis",
                      "kinematic_settle_ticks": 6, "settle_ticks": 24, "withdrawal_settle_ticks": 45},
        "contract": {"pool_a_tray": data_a, "pool_b_rack": data_b,
                     "units": {"carry_goal_pose": ["m", "m", "rad"], "tip": "m", "q": "arm rad, fingers m"},
                     "exclusions": ["audit_meta.json", "contact_check", "scoring_only terminal PNGs"],
                     "group_ids": "Split metadata only. Do not encode as model inputs.",
                     "lift_input": "Lift exports wrist RGB and q_lift. Use a wrist-only or missing-workspace path at lift.",
                     "empty_nest_frame": "Captured on the same paused start tick before preparation of the hold.",
                     "failed_transport": "Flags govern stage validity. Any saved final frame after a failed carry is an attempted handoff."},
        "fixture_c_paper": {
            "status": "Reserved paper design. No simulator runs or RGB inspection before model seal.",
            "base": "Fixture A body, tab, seat, end stops, and corner key. Right workspace for initial sealed geometry test.",
            "lip_ledge_center_fixture_xyz_m": [0.030, 0.021, 0.033],
            "lip_ledge_size_m": [0.012, 0.013, 0.004],
            "lip_post_center_fixture_xyz_m": [0.030, 0.023, 0.019],
            "lip_post_size_m": [0.012, 0.009, 0.024],
            "negative_x_guide_centers": [[-0.024, -0.0165], [-0.024, 0.0165]],
            "positive_x_guide_centers": [[0.035, -0.0165], [0.035, 0.0165]],
            "guide_size_m": [0.015, 0.005, 0.011],
            "body_rgb_linear": [0.28, 0.38, 0.46],
            "hypothesis": "Shift the near ledge away from moderate positive holds and move the negative guides inward. A visible corridor change may change the best hold while the coarse lip designation remains near.",
            "full_pool_b_support_proposal": "Qualify adjustable A lip positions -12, +8, +16, +24 and +32 mm and guide positions 24 to 35 mm as separate factors. Keep the exact C combination and finish out of the practice pool.",
        },
        "outcome_rubric": "Visible tab flush within the guides and end stops after withdrawal and 45 ticks supports seated. Perched, backwards, dropped, and retained are missed. Ambiguous RGB is unknown.",
        "forbidden_sim_fields": "No runtime payload pose reads, contact flags, hidden success or segmentation buffers are exported as observations or labels.",
    })
    write(OUT/"jobs.audit.json", block)


if __name__ == "__main__":
    main()
