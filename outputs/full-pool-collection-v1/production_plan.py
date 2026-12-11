"""Seal the two production plans from the separate, reviewed qualification."""
from collections import defaultdict
from statistics import median

import plan


def qualify_and_seal():
    root = plan.OUT / plan.DIRS["qualification"]
    checks = plan.read(root / "verification.json")
    rows = plan.read(root / "audit/rgb-and-encoder-checks.json")
    operation = checks["operation_counts"]
    assert checks["attempts"] == operation["place_executed"] == 72
    assert all(row["brass_area_px"] >= 100 and row["orange_area_px"] < 80
               and row["flat_patch_noise"] < .25 for row in rows)
    # Keep the five lip levels and a guide sweep spanning both endpoints.
    # Omitting the nearest interior step to the baseline fits the 144-attempt design.
    geometries = [list(geometry) for geometry in plan.QUAL_GRID if geometry != (8, 33)]
    outcomes = defaultdict(dict)
    hold_rows = defaultdict(list)
    for row in rows:
        trial = row["trial_id"]
        audit = plan.read(root / "audit/trials" / trial / "audit_meta.json")
        side, prep = row["side"], row["grasp_offset_mm"]
        geometry = row["lip_x_mm"], row["guide_abs_x_mm"]
        outcomes[f"{side}/{geometry[0]}/{geometry[1]}"][str(prep)] = row["label"]
        assert audit["place_executed"] and "arrival_hold_reader_error" not in audit
        hold_rows[(side, prep)].append((audit["arrival_rgb_hold_center_mm"], audit["withdrawal_tip_z_m"]))

    summaries = {}
    for (side, prep), observations in hold_rows.items():
        center, withdrawal = zip(*observations)
        summaries[f"{side}/{prep}"] = dict(
            arrival_wrist_visible=len(observations),
            wrist_rgb_center_mm_median=round(median(center), 2),
            wrist_rgb_center_mm_within_matched_group_range=round(max(center) - min(center), 2),
            withdrawal_tip_mm_min=round(1000 * min(withdrawal), 2),
            withdrawal_tip_mm_max=round(1000 * max(withdrawal), 2),
            withdrew_at_least_105mm=sum(z >= .105 for z in withdrawal),
        )
    recipes = [prep for prep in plan.HOLD_RECIPES if all(
        summaries[f"{side}/{prep}"]["withdrew_at_least_105mm"] == 9 for side in plan.GOALS)]
    assert recipes == [-12, 12, 32], recipes
    assert all({"seated", "missed"}.issubset({outcomes[f"{side}/{lip}/{guide}"][str(prep)]
                for lip, guide in geometries for prep in recipes}) for side in plan.GOALS)
    assert all([outcomes[f"{side}/-12/35"][str(prep)], outcomes[f"{side}/8/35"][str(prep)]]
               == expected for side in plan.GOALS
               for prep, expected in ((-12, ["missed", "seated"]), (12, ["seated", "missed"])))
    assert all([outcomes[f"{side}/8/24"]["-12"], outcomes[f"{side}/8/27"]["-12"]]
               == ["missed", "seated"] for side in plan.GOALS)
    plan.write(root / "qualification.json", dict(
        attempts=72, known_labels=checks["labels"]["all"],
        verification_sha256=plan.digest(root / "verification.json"),
        pilot_readout="Warm mini-pilot grip ranking uses observations after pickup and carry.",
        geometry_observability=checks["geometry_visibility"],
        outcomes_by_side_lip_guide_and_prep=outcomes,
        hold_execution= summaries,
        blind_review="Shuffled settled workspace RGB and far-end RGB, 45 ticks after withdrawal attempt.",
        failures="50 visible retained tabs and four raised over an end stop. Nine right-side -32 mm "
                 "withdrawals ended below 105 mm. All 72 trials executed PLACE.",
        production_geometries=geometries, production_prep_recipes=recipes,
        production_geometry_rule="Five lip positions at 35 mm guides; four symmetric guide settings at "
            "+8 mm lip, including both endpoints and the observed 24-to-27 mm change. The 33 mm "
            "variant was visually resolved and redundant for the 144-attempt design.",
        production_hold_rule="Use the three preparation recipes that withdrew to at least 105 mm "
            "on both sides in all qualification attempts. Include every production cell and attempt "
            "without outcome quotas, replacement or rejection. Each of three sessions per side "
            "runs all geometry and preparation cells, with fresh matched jitter per hold group.",
    ))
    # The qualification module and its sealed inputs stay byte-for-byte intact.
    plan.HOLD_RECIPES = tuple(recipes)
    for mode in ("a", "b"):
        out = plan.new_plan(mode, geometries if mode == "b" else None)
        manifest = plan.read(out / "manifest.json")
        assert manifest["count"] == {"a": 180, "b": 144}[mode]
        print(out)


if __name__ == "__main__":
    qualify_and_seal()
