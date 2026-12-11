"""Auditable first-reset tests, outside both production pools."""
from pathlib import Path

from plan import CODE, GOALS, OUT, PILOT, ROOT, STOPS, digest, key, read, write

BASE = OUT / "fixture-a-first-reset-qualification-v2"


def seal(mode):
    pool = OUT / ("pool-a-v1" if mode == "a" else "pool-b-fixture-a-v1")
    manifest = read(pool / "manifest.json")
    manifest.pop("qualification_sha256", None)
    manifest["collection_sha256"] = {str(p.relative_to(ROOT)): digest(p)
                                     for p in sorted(CODE.glob("*.py"))}
    manifest["capture"]["startup_physics_ticks"] = 6
    manifest["dataset"] = f"first-reset-{mode}"
    manifest["collection_mode"] = "a" if mode == "a" else "qualification"
    manifest["randomization_seed"] = 42267631 if mode == "a" else 42335779
    plans = []
    if mode == "a":
        sessions = read(pool / "audit/jobs.json")
        first_close = [s["jobs"][0] for s in sessions if s["jobs"][0]["stop_condition"] == "stop_close"]
        for j in first_close:
            group = key("fixed-start-a", j["trial_id"])
            cases = [("stop_close", "first"), ("stop_far", "far_control"), ("free", "free_control"),
                     ("stop_close", "repeat")]
            jobs = [dict(j, trial_id=key(group, name), group=group, stop_condition=cond,
                         stop_gap_mm=STOPS[cond], check=name, source_production_trial=j["trial_id"])
                    for cond, name in cases]
            plans.append(dict(session_id=group, split="qualification", jobs=jobs))
    else:
        for side in GOALS:
            for prep, contrast in ((-12, (8, 24)), (12, (-12, 35))):
                group = key("fixed-start-b", side, prep)
                cases = [(contrast, "first"), ((8, 35), "baseline"), (contrast, "repeat")]
                # Verify the two uncertain original qualification first resets
                # at their originally issued geometry, with a working warm start.
                if (side, prep) == ("left", -12):
                    cases.append(((8, 33), "original_left_first_geometry"))
                jog = (.31, -.49, 1.18) if side == "left" else (-.77, .20, -.65)
                jobs = [dict(trial_id=key(group, name), group=group, side=side,
                             carry_goal_pose=GOALS[side], reset_jitter=jog, lip_x_mm=geom[0],
                             guide_abs_x_mm=geom[1], grasp_offset_mm=prep, check=name)
                        for geom, name in cases]
                if (side, prep) == ("right", 12):
                    jobs.append(dict(jobs[-1], trial_id=key(group, "old_right_first"),
                                     lip_x_mm=32, grasp_offset_mm=32,
                                     check="original_right_first_geometry"))
                plans.append(dict(session_id=group, split="qualification", jobs=jobs))
    manifest["count"] = sum(len(s["jobs"]) for s in plans)
    manifest["session_count"] = len(plans)
    manifest["session_order"] = [s["session_id"] for s in plans]
    root = BASE / mode
    (root / "audit").mkdir(parents=True)
    (root / "logs").mkdir()
    if mode == "b":
        (root / "scoring").mkdir()
    write(root / "manifest.json", manifest)
    write(root / "audit/jobs.json", plans)
    (root / "manifest.sha256").write_text("".join(
        f"{digest(root / f)}  {f}\n" for f in ("manifest.json", "audit/jobs.json")))
    return root


if __name__ == "__main__":
    for key_ in ("a", "b"):
        print(seal(key_))
