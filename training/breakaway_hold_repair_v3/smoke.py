"""Blind-review the smoke outcomes and choose the prescribed qualifying height."""
import argparse
from statistics import mean

from training.guide_reversal.review import completed, pool_review, terminal_labels, terminal_paths

import numpy as np

from training.breakaway_hold_repair.diagnose import hand_view
from training.breakaway_hold_repair_v2.arrival_depth import estimate_depth

from .common import CANDIDATE_Z_M, OUT, WINNERS, log, read, seal, verify, write
from .protocol import THRESHOLDS, load_stage


def gate(rows):
    candidates = []
    d0, d1 = THRESHOLDS["depth_range_mm"]
    y0, y1 = THRESHOLDS["top_y_range"]
    for z in CANDIDATE_Z_M:
        block = [row for row in rows if row["grasp_z_m"] == z]
        if len(block) != 4 or len({(r["setting"], r["grasp_offset_mm"]) for r in block}) != 4:
            raise ValueError("Expected all four setting/hold combinations per candidate")
        depths = [row["depth_mm"] for row in block]
        average = mean(depths) if all(d is not None for d in depths) else None
        checks = dict(lift_arrival_readable=all(r["lifted"] and r["arrived"] and r["label"] != "unknown" for r in block),
                      physical_reversal=all(r["label"] == ("seated" if r["grasp_offset_mm"] == WINNERS[r["setting"]]
                                                            else "missed") for r in block),
                      depth=average is not None and d0 <= average <= d1,
                      positive_top_y=all(r["top_y"] is not None and y0 <= r["top_y"] <= y1 for r in block
                                         if r["grasp_offset_mm"] == 12))
        candidates.append(dict(grasp_z_m=z, mean_depth_mm=average, checks=checks, qualifies=all(checks.values())))
    allowed = [row for row in candidates if row["qualifies"]]
    selected = min(allowed, key=lambda r: abs(r["mean_depth_mm"] - THRESHOLDS["target_depth_mm"])) if allowed else None
    return dict(passed=bool(allowed), deep_z_m=selected["grasp_z_m"] if selected else None, candidates=candidates)


def measure(folder, sessions):
    labels = terminal_labels(folder, sessions)
    rows = []
    for session in sessions:
        for job in session["jobs"]:
            tid = job["trial_id"]
            audit = read(folder / "audit/trials" / tid / "audit_meta.json")
            trial = folder / "trials" / tid
            record = read(trial / "record.json")
            rgb, _, view = hand_view(trial / "arrival-wrist.png")
            with np.load(trial / "encoders.npz", allow_pickle=False) as enc:
                depth = estimate_depth(rgb, enc["q_arrival_hist"][-1])
            rows.append(dict(trial_id=tid, grasp_z_m=job["grasp_z_m"], setting=job["setting"],
                             grasp_offset_mm=job["grasp_offset_mm"], label=labels[tid],
                             lifted=audit["lifted_encoder"], arrived=record["arrived_encoder"],
                             arrival_rgb_hold_center_mm=audit.get("arrival_rgb_hold_center_mm"),
                             top_y=view["top_y"], depth_mm=depth["depth_mm"] if depth else None))
    return sorted(rows, key=lambda r: (r["grasp_z_m"], r["setting"], r["grasp_offset_mm"]))


def run(action):
    assert hasattr(pool_review, "stage")
    folder, _, sessions = load_stage("smoke")
    completed(folder, sessions)
    scoring = folder / "scoring"
    if action == "stage":
        pool_review.stage(folder)
        names = ["blind-review-key.json", *[str(p.relative_to(scoring)) for p in
                                           sorted((scoring / "blind-review").glob("panel-*.png"))]]
        write(scoring / "blind-review-input.json", seal(scoring, names))
    elif action == "publish":
        verify(scoring, read(scoring / "blind-review-input.json"))
        pool_review.publish(folder, terminal_paths(folder))
        terminal_labels(folder, sessions)
    else:
        rows = measure(folder, sessions)
        receipts = seal(OUT, ["smoke/manifest.sha256.json", "smoke/scoring/blind-review-input.json",
                              "smoke/scoring/review-receipt.json"])
        result = dict(gate(rows), trials=rows, review_sha256=receipts)
        write(OUT / "results/smoke.json", result)
        print({k: v for k, v in result.items() if k in ("passed", "deep_z_m", "candidates")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "publish", "verify"))
    args = parser.parse_args()
    log("smoke")
    run(args.action)
