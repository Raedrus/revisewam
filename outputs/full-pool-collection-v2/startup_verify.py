"""Check the first-reset fix from observed motion and blind visual labels."""
from pathlib import Path

from plan import OUT, digest, read, write
from verify import motion, pickup_view, rgb, visibility

ROOT = OUT / "fixture-a-first-reset-qualification-v2"


def verify():
    mode_a = ROOT / "a"
    mode_b = ROOT / "b"
    evidence = {"a": [], "b": []}
    for mode, root in (("a", mode_a), ("b", mode_b)):
        assert (root / "logs/run-status.tsv").read_text().splitlines()[-1].startswith("DONE\t")
        manifest = read(root / "manifest.json")
        sessions = read(root / "audit/jobs.json")
        assert sum(len(s["jobs"]) for s in sessions) == manifest["count"]
        for s in sessions:
            for job in s["jobs"]:
                tid = job["trial_id"]
                trial = root / "trials" / tid
                audit = root / "audit/trials" / tid
                meta = read(audit / "audit_meta.json")
                rec = read(trial / "record.json")
                assert meta["startup_physics_ticks"] == 6 and rec["arrived_encoder"]
                result = dict(trial_id=tid, check=job["check"], side=job["side"])
                if mode == "a":
                    result["condition"] = job["stop_condition"]
                    result["source_production_trial"] = job["source_production_trial"]
                    result["motion"] = movement = motion(audit, meta)
                    result["rgb_stop"] = view = pickup_view(trial / "start-workspace.png")
                    slip = movement["relative_slide_mm"]
                    if job["stop_condition"] == "stop_close":
                        assert slip >= 20 and view["green_pixels"] >= 30, result
                    elif job["stop_condition"] == "stop_far":
                        assert abs(slip) < 2 and view["green_pixels"] >= 30, result
                    else:
                        assert abs(slip) < 2 and view["green_pixels"] == 0, result
                else:
                    assert meta["withdrawal_tip_z_m"] >= .105
                    assert meta["settled_tick"] - meta["withdrawal_end_tick"] == 45
                    crop = visibility(rgb(trial / "prepickup-nest-crop.png", (384, 256)))
                    assert crop["brass_area_px"] >= 100 and crop["flat_patch_noise"] < .25
                    result.update(lip_x_mm=job["lip_x_mm"], guide_abs_x_mm=job["guide_abs_x_mm"],
                                  seating=read(trial / "labels.json")["visual_seat"])
                    if job["check"] == "original_left_first_geometry":
                        expected = "seated"
                    elif job["check"] == "original_right_first_geometry":
                        expected = "missed"
                    elif job["grasp_offset_mm"] == -12:
                        expected = "seated" if job["check"] == "baseline" else "missed"
                    else:
                        expected = "missed" if job["check"] == "baseline" else "seated"
                    assert result["seating"] == expected, result
                evidence[mode].append(result)
    write(ROOT / "startup-verification.json", dict(
        passed=True, startup_physics_ticks=6, counts={mode: len(rows) for mode, rows in evidence.items()},
        evidence=evidence, rack_review_sha256=digest(mode_b / "scoring/review-receipt.json"),
        replay_scope="Two original close-stop first-reset commands and both Fixture A first-reset "
                     "contrasts on each side. Diagnostic trials stay outside the production pools.",
    ))


if __name__ == "__main__":
    verify()
