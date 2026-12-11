"""Join published blinded reviews and evaluate the prespecified physical gates."""
import argparse
from collections import Counter, defaultdict
import math
import sys

from .protocol import (COMPARISONS, HOLDS, LIPS, OUT, PYTHON, digest, load_stage, read,
                       record_command, stage_root, write)
from .review import arrival_labels, completed, terminal_labels
from .smoke import landmarks, rgb128

NEGATIVE_WINS = ["seated", "missed"]
POSITIVE_WINS = ["missed", "seated"]


def comparable(left, right, reviewed):
    status, note = reviewed[tuple(sorted((left["trial_id"], right["trial_id"])))]
    av, bv = (row["arrival_hold_mm"] for row in (left, right))
    delta = abs(av - bv) if av is not None and bv is not None else None
    reason = None
    if not (left["arrived"] and right["arrived"]):
        reason = "failed arrival"
    elif status != "comparable":
        reason = f"wrist review {status}"
    elif delta is None:
        reason = "missing RGB hold estimate"
    elif delta > 3:
        reason = "hold estimate differs by over 3 mm"
    return dict(comparable=reason is None, reason=reason, rgb_estimate_delta_mm=delta,
                wrist_review=status, note=note)


def cells(rows):
    result = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        block = (row["session_id"], row["lip_x_mm"], tuple(row["magnitude_set_mm"]))
        result[block][row["setting"]][row["grasp_offset_mm"]] = row
    return result


def compare(block, settings, comparison, reviewed):
    left, right = comparison
    pairs = {key: [settings[key][hold]["label"] for hold in HOLDS] for key in comparison}
    matches = {str(hold): comparable(settings[left][hold], settings[right][hold], reviewed) for hold in HOLDS}
    direction = None
    if all(match["comparable"] for match in matches.values()):
        if pairs[left] == NEGATIVE_WINS and pairs[right] == POSITIVE_WINS:
            direction = [left, right]
        elif pairs[left] == POSITIVE_WINS and pairs[right] == NEGATIVE_WINS:
            direction = [right, left]
    return dict(session_id=block[0], lip_x_mm=block[1], magnitude_set_mm=list(block[2]),
                comparison=list(comparison), outcomes=pairs, arrival_matching=matches, direction=direction)


def choose(comparisons):
    for comparison in COMPARISONS:
        for lip in LIPS:
            blocks = [row for row in comparisons if row["comparison"] == list(comparison) and row["lip_x_mm"] == lip]
            if len(blocks) == 2 and blocks[0]["direction"] and blocks[0]["direction"] == blocks[1]["direction"]:
                return dict(lip_x_mm=lip, comparison=list(comparison),
                            negative_wins=blocks[0]["direction"][0], positive_wins=blocks[0]["direction"][1],
                            change="two-end redistribution" if comparison == ("IO", "OI") else "one-end change")
    return None


def collect_rows(folder, manifest, sessions, labels):
    rows = []
    for session in sessions:
        for job in session["jobs"]:
            tid = job["trial_id"]
            public = folder / "trials" / tid
            record = read(public / "record.json")
            if set(record) != set(manifest["contract"]["record_fields"]) or (
                record["trial_id"], record["matched_hold_group"], record["carry_goal_pose"]
            ) != (tid, job["group"], job["carry_goal_pose"]):
                raise ValueError(f"Production Pool B record schema or identity differs for {tid}")
            audit = read(folder / "audit/trials" / tid / "audit_meta.json")
            tick = audit["arrival_capture_tick"]
            if (audit["arrival_hist_ticks"] != list(range(tick - 3, tick + 1))
                or audit["settled_tick"] - audit["settle_start_tick"] != 45
                or audit["place_executed"] != record["arrived_encoder"]
                or audit["session_id"] != session["session_id"]
                or any(audit[key] != value for key, value in job.items())):
                raise ValueError(f"Placement provenance differs from the plan for {tid}")
            center = audit.get("arrival_rgb_hold_center_mm")
            visible = True
            try:
                landmarks(rgb128(public / "prepickup-nest-crop.png"))
            except ValueError:
                visible = False
            rows.append(dict(job, session_id=session["session_id"], label=labels[tid],
                             arrived=record["arrived_encoder"], lifted=audit["lifted_encoder"],
                             geometry_visible=visible, withdrawal_tip_z_m=audit.get("withdrawal_tip_z_m"),
                             arrival_hold_mm=center if center is not None and math.isfinite(center) else None,
                             transport_failure=next((audit[key] for key in ("localization_error", "hold_reader_error")
                                                     if key in audit),
                                                    "carry failed arrival" if audit["lifted_encoder"]
                                                    else "pickup failed lift") if not record["arrived_encoder"] else None))
    return rows


def evaluate(stage, *, out=OUT):
    folder = stage_root(stage, out)
    manifest, sessions = load_stage(folder)
    completed(folder, sessions)
    reviewed = arrival_labels(folder)
    labels = terminal_labels(folder, sessions)
    rows = collect_rows(folder, manifest, sessions, labels)
    block_cells = cells(rows)
    selection = manifest["selection"]
    contrasts = [selection["comparison"]] if selection else COMPARISONS
    comparisons = [compare(block, settings, contrast, reviewed)
                   for block, settings in sorted(block_cells.items()) for contrast in contrasts]
    if stage == "qualification":
        selection = choose(comparisons)
        strict = sum(row["direction"] is not None for row in comparisons)
        passed = selection is not None
    else:
        predicted = [selection["negative_wins"], selection["positive_wins"]]
        strict = sum(row["direction"] == predicted for row in comparisons)
        passed = strict >= 3 if stage in ("confirmation", "development", "locked") else None
    by_cell = defaultdict(Counter)
    for row in rows:
        counter = by_cell[row["lip_x_mm"], row["negative_guide_abs_mm"], row["positive_guide_abs_mm"],
                          row["setting"], row["grasp_offset_mm"]]
        counter.update(["attempted", row["label"]])
        counter["arrived"] += row["arrived"]
        counter["visible"] += row["geometry_visible"]
    for comparison in comparisons:
        block = comparison["session_id"], comparison["lip_x_mm"], tuple(comparison["magnitude_set_mm"])
        for hold, match in comparison["arrival_matching"].items():
            for setting in comparison["comparison"]:
                row = block_cells[block][setting][int(hold)]
                by_cell[row["lip_x_mm"], row["negative_guide_abs_mm"], row["positive_guide_abs_mm"],
                        setting, int(hold)]["comparable_pair_memberships"] += match["comparable"]
    ordered = [dict(session_id=key[0], lip_x_mm=key[1], magnitude_set_mm=list(key[2]),
                    outcomes={setting: [pair[hold]["label"] for hold in HOLDS]
                              for setting, pair in value.items()})
               for key, value in sorted(block_cells.items())]
    result = dict(stage=stage, selection=selection, passed=passed, scheduled_trials=manifest["count"],
                  attempted_trials=len(rows), arrived_trials=sum(r["arrived"] for r in rows),
                  readable_trials=sum(r["label"] != "unknown" for r in rows),
                  transport_failures=sum(not r["arrived"] for r in rows),
                  placement_misses=sum(r["arrived"] and r["label"] == "missed" for r in rows),
                  scheduled_resets=len(sessions), strict_reversal_comparisons=strict,
                  per_cell=[dict(lip_x_mm=lip, negative_guide_abs_mm=n, positive_guide_abs_mm=p,
                                 setting=setting, grasp_offset_mm=hold, **counts)
                            for (lip, n, p, setting, hold), counts in sorted(by_cell.items())],
                  ordered_outcomes=ordered, comparison_results=comparisons, trials=rows,
                  selection_rule={"prefer": [list(pair) for pair in COMPARISONS], "lips_mm": list(LIPS)},
                  receipts_sha256={
                      str(name): digest(folder / name) for name in
                      ("manifest.sha256.json", "audit/arrival-review-receipt.json", "scoring/review-receipt.json")
                  })
    write(out / "results" / f"{stage}.json", result)
    print({key: result[key] for key in ("stage", "passed", "selection", "attempted_trials", "arrived_trials",
                                      "readable_trials", "strict_reversal_comparisons")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualification", "confirmation", "train", "development", "locked"))
    options = parser.parse_args()
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.physical", *sys.argv[1:]])
    evaluate(options.stage)
