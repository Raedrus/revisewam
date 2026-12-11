"""Render the completed stages and stopping gate from experiment receipts."""
from pathlib import Path
import sys

from .protocol import OUT, PYTHON, digest, read, record_command, stage_root, write


def optional(path):
    return read(path) if path.is_file() else None


def fraction(numerator, denominator):
    return f"{numerator}/{denominator}"


def stage_table(receipt):
    lines = ["| Reset | Lip (mm) | Guide magnitudes (I/O mm) | OO | IO | OI | II |",
             "|---|---:|---|---|---|---|---|"]
    for block in receipt["ordered_outcomes"]:
        by_geometry = [" / ".join(block["outcomes"][key]) if key in block["outcomes"] else "—"
                       for key in ("OO", "IO", "OI", "II")]
        reset = block["session_id"][:8]
        lip = block["lip_x_mm"]
        magnitudes = "/".join(map(str, block["magnitude_set_mm"]))
        lines.append(f"| {reset} | {lip:+} | {magnitudes} | " + " | ".join(by_geometry) + " |")
    return "\n".join(lines)


def failed_gate(qual, confirmation, dev, locked_scores):
    if qual and not qual["passed"]:
        if qual["strict_reversal_comparisons"] == 0:
            return ("Qualification stopped the experiment. No fixed-lip guide contrast produced "
                    "opposite exclusive winners with comparable arrival holds in either reset.")
        return ("Qualification stopped the experiment. No fixed-lip guide contrast reproduced the "
                "same strict reversal direction in both resets.")
    if confirmation and not confirmation["passed"]:
        return ("Independent confirmation stopped the experiment. The prescribed physical reversal "
                f"recurred in {confirmation['strict_reversal_comparisons']} of 4 resets, below the 3-of-4 gate.")
    if dev and not dev["passed"]:
        if dev["reason"] == "insufficient physical support":
            return ("The development gate stopped the experiment before fitting. "
                    f"The prescribed physical reversal recurred in {dev['physical_reversals']} of 4 "
                    "development resets, below the 3-of-4 threshold.")
        return f"Development stopped the experiment due to {dev['reason']}."
    if locked_scores and not locked_scores["passed"]:
        return "The held-out Fixture A check failed the prespecified physical or model threshold."
    if locked_scores:
        return "The observed-hold model passed the locked Fixture A check."
    return None


def report():
    results = OUT / "results"
    smoke = read(stage_root("smoke") / "verification.json")
    qualification = optional(results / "qualification.json")
    confirmation = optional(results / "confirmation.json")
    dev = optional(results / "development-gate.json")
    locked_scores = optional(results / "locked-scores.json")
    gate = failed_gate(qualification, confirmation, dev, locked_scores)
    text = ["# Fixture A guide reversal", "",
            "In Isaac Sim, the right rack crossed the two prepared holds (−12 and +12 mm) with "
            "independent guide positions at fixed lip centers. Seating was scored from shuffled "
            "workspace and far-end RGB after withdrawal and 45 settle ticks. "
            "Codex reviewed the anonymous arrival panels before the anonymous seating panels."]
    if gate:
        text.extend(("", gate))
    text.extend(("", "## Observation and control boundary", "",
                 "Guide and lip coordinates and reset jitter set up the simulator. The issued hold offset "
                 "is the GRASP command. CARRY and PLACE use the RGB-derived nest and lift hold estimate, "
                 "with measured joint and finger feedback. The seating model receives the 128 × 128 empty "
                 "nest crop, hand-focused wrist RGB and four measured finger ticks. The crop uses a fixed "
                 "public task goal. Terminal RGB supplies labels and records the physical outcome.", "",
                 "The frozen GRASP, CARRY and PLACE routines are scripted and sensor-based. Learning the "
                 "grasp and placement actions remains follow-up work."))
    text.extend(("", "## Capture qualification", "",
                 f"The smoke check {'passed' if smoke['passed'] else 'failed'} with "
                 f"{sum(row['passed'] for row in smoke['contrasts'])}/{len(smoke['contrasts'])} "
                 "independent-end movement checks across two fresh adapter processes. "
                 "The capture used 6 startup physics ticks, 30 startup renders and 8 reset renders."))
    if smoke["contrasts"]:
        moved = [abs(r["deltas_px"][r["moved"]][0]) for r in smoke["contrasts"]]
        repeat = max(smoke["repeat_position_variation_px"].values())
        sym = max(r["mean_rgb_difference"] for r in smoke["symmetric"])
        text.extend(("", f"The commanded end moved {min(moved):.2f}–{max(moved):.2f} pixels in the "
                     f"128 × 128 input. Maximum repeat-capture landmark variation was {repeat:.2f} pixels. "
                     f"The largest symmetric reference RGB error was {sym:.3f} gray levels per channel."))
    text.extend(("", "The first symmetric comparison used unequal render histories. The final smoke "
                 "run matched the startup and reset sequence for the old and new adapters. The "
                 "initial capture and the independent review-script fault are preserved.",
                 "",
                 "[Smoke verification](../qualification/smoke/verification.json) · "
                 "[Initial smoke evidence](../qualification-first-smoke/smoke/verification.json) · "
                 "[Review-script fault attempt](../qualification-smoke-review-fault/qualification/smoke/logs)"))
    stages = [(name, optional(results / f"{name}.json"))
              for name in ("qualification", "confirmation", "train", "development", "locked")]
    for name, receipt in stages:
        if not receipt:
            continue
        heading = {"qualification": "Qualification", "confirmation": "Independent confirmation",
                   "train": "Practice training split", "development": "Practice development split",
                   "locked": "Held-out Fixture A geometry check"}[name]
        relative = Path("..") / stage_root(name).relative_to(OUT)
        # Put the full grid in the handback for any physical gate that could stop the run.
        text.extend(("", f"## {heading}", "",
                     f"{receipt['scheduled_resets']} independent reset blocks. "
                     f"Scheduled {receipt['scheduled_trials']}, attempted {receipt['attempted_trials']}, "
                     f"arrived {receipt['arrived_trials']}, and readable {receipt['readable_trials']}. "
                     f"Transport failures {receipt['transport_failures']}. "
                     f"Placement misses after arrival {receipt['placement_misses']}.", "",
                     "Each cell gives the ordered (−12 mm, +12 mm) outcomes.", "",
                     stage_table(receipt)))
        joins = receipt["comparison_results"]
        matched = sum(match["comparable"] for row in joins for match in row["arrival_matching"].values())
        scheduled = sum(len(row["arrival_matching"]) for row in joins)
        visible = sum(row["geometry_visible"] for row in receipt["trials"])
        text.extend(("", f"Comparable arrival pairs {fraction(matched, scheduled)}. "
                     f"The landmark detector resolved both ends and lip in "
                     f"{visible}/{receipt['attempted_trials']} model crops."))
        if name == "qualification":
            if (results / "qualification-visibility-review.json").is_file():
                text.extend(("", "The landmark detector flagged two crops. Visual review resolved both "
                             "guide ends and the lip in each crop. The detector counts above are preserved.",
                             "[Flagged model crops](qualification-visibility-review.png)", ""))
            for lip in (32, 24):
                rows = [row for row in joins if row["lip_x_mm"] == lip]
                maximum = max(sum(row["direction"] == [a, b] for row in rows if row["comparison"] == pair)
                              for pair in receipt["selection_rule"]["prefer"] for a, b in (pair, pair[::-1]))
                text.append(f"At {lip:+} mm, the best same-direction comparison had "
                            f"{maximum}/{receipt['scheduled_resets']} reversals.")
            choice = receipt["selection"]
            if choice:
                text.append(f"Selected {choice['change']} at {choice['lip_x_mm']:+} mm. "
                            f"The negative hold won at {choice['negative_wins']} and the positive hold "
                            f"won at {choice['positive_wins']}.")
        elif name == "train":
            direction = [receipt["selection"]["negative_wins"], receipt["selection"]["positive_wins"]]
            for magnitudes in sorted({tuple(row["magnitude_set_mm"]) for row in joins}):
                matched = [row for row in joins if tuple(row["magnitude_set_mm"]) == magnitudes]
                count = sum(row["direction"] == direction for row in matched)
                text.append(f"Prescribed physical reversals at {magnitudes[0]}/{magnitudes[1]} mm "
                            f"{count}/{len(matched)} reset blocks.")
            text.append("Both magnitude sets used the same eight reset blocks.")
        else:
            text.append(f"Prescribed physical reversals {receipt['strict_reversal_comparisons']}/{len(joins)}.")
        text.extend(("", f"[Full trial and comparison table]({name}.json) · "
                     f"[Manifest hashes]({relative}/manifest.sha256.json) · "
                     f"[Arrival review]({relative}/audit/arrival-review-receipt.json) · "
                     f"[Terminal review]({relative}/scoring/review-receipt.json)"))
    baseline = optional(results / "confirmation-baseline.json")
    if baseline:
        text.extend(("", "## Unchanged checkpoint baseline", "",
                     "| Seed | Joint reversals / scheduled resets | Model reversals | Physical reversals |",
                     "|---:|---:|---:|---:|"))
        for seed, row in baseline["seeds"].items():
            text.append(f"| {seed} | {row['joint_reversals']}/{row['scheduled_blocks']} | "
                        f"{row['model_reversals']} | {row['physical_reversals']} |")
        text.extend(("", "[Per-seed margins and branch scores](confirmation-baseline.json)"))
    if dev and "original" in dev:
        text.extend(("", "## Development model results", "",
                     "| Model | Joint reversals by seed (0 / 1 / 2) |",
                     "|---|---|"))
        for arm, rows in (("original", dev["original"]), *dev["warm_starts"].items()):
            absolute = " / ".join(f"{r['new_development']['joint_reversals']}/"
                                  f"{r['new_development']['scheduled_blocks']}" for r in rows.values())
            text.append(f"| {arm} | {absolute} |")
        text.extend(("", "[Development results](development-gate.json)"))
    elif dev and not dev["passed"]:
        text.extend(("", "## Run status at the development gate", "",
                     "The 128 practice training trials and 32 development trials completed blind review. "
                     "No fitting or checkpoint selection took place. The 32 scheduled locked-A trials "
                     "remain in the frozen manifest with zero attempts. No pre-pickup evaluation ran.",
                     "",
                     "[Development gate](development-gate.json) · "
                     "[Locked manifest hashes](../practice/locked/manifest.sha256.json)"))
    if locked_scores:
        text.extend(("", "## Locked model results by seed", "",
                     "| Model | Joint reversals by seed (0 / 1 / 2) |",
                     "|---|---|"))
        for arm, rows in locked_scores["arms"].items():
            absolute = " / ".join(f"{r['joint_reversals']}/{r['scheduled_blocks']}" for r in rows.values())
            text.append(f"| {arm} | {absolute} |")
        text.extend(("", "[Locked branch scores and margins](locked-scores.json)"))
    prepickup = optional(results / "prepickup.json")
    if prepickup:
        text.extend(("", "## Sealed pre-pickup choices", "",
                     f"{prepickup['scenes']} matched scenes and {prepickup['branches']} executed branches. "
                     f"The best constant command seated {prepickup['best_constant']} scenes. "
                     f"At least one executed branch seated in {prepickup['best_executed']} scenes. "
                     f"{prepickup['unknown']} terminal outcomes were unreadable.", "",
                     "| Seed | Candidate seated scenes | Original seated scenes |",
                     "|---:|---:|---:|"))
        for seed, row in prepickup["seeds"].items():
            text.append(f"| {seed} | {row['first_pass']['candidate']} | {row['first_pass']['original']} |")
        text.extend(("", "[Choices and failed-scene diagnostics](prepickup.json)"))
    last = next((name for name, receipt in reversed(stages) if receipt), "smoke")
    if prepickup:
        last = "pre-pickup"
    text.extend(("", f"Last completed collection and review stage **{last}**.", "",
                 "[Exact commands](commands.log) · [Source and checkpoint hashes](provenance.json)"))
    (results / "REPORT.md").write_text("\n".join(text) + "\n")
    receipt = results / "report.sha256.json"
    if receipt.exists():
        receipt.unlink()
    write(receipt, {"REPORT.md": digest(results / "REPORT.md"),
                    "report_generator": digest(Path(__file__))})
    return last


if __name__ == "__main__":
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.report", *sys.argv[1:]])
    print(report())
