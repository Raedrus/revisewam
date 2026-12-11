"""Verify PhysX and decision lineage, then evaluate the precommitted miss."""
from collections import Counter

import numpy as np
import torch

from training.fixture_b_zeroshot.common import receipt_files
from training.fixture_b_zeroshot.diagnose_archived import (
    COMMANDS, MODES, SEEDS, arrival_batch, choices, load_models, score_sensors, start_batch, summarize,
)
from training.fixture_b_zeroshot.scene_runner import seat_from_b_bounds
from training.fixture_b_zeroshot.score import reference_metrics
from training.fixture_seat_evaluation.terminal import score_terminal
from training.rack_skills import finger_gap_m, tip_pose

from .decision import verify_decisions, verify_start
from .protocol import OUT, confirmation, read, verify, verify_precommit, write


def read_branch(job, cmd, decision_sha):
    tid = job["branches"][str(cmd)]
    receipt = OUT / "audit/attempts" / tid / "receipt.json"
    entry = read(receipt)
    if (entry["trial_id"], entry["scene_id"], entry["command_mm"], entry["decision_seal_sha256"]) != (
        tid, job["scene_id"], cmd, decision_sha
    ):
        raise ValueError(f"Receipt identity mismatch for {tid}")
    if not (OUT / "decisions.sha256.json").stat().st_mtime_ns <= entry["started_ns"] <= receipt.stat().st_mtime_ns:
        raise ValueError(f"Invalid seal chronology for {tid}")
    if set(entry["files_sha256"]) != set(receipt_files(tid)):
        raise ValueError(f"Receipt membership differs for {tid}")
    verify(OUT, entry["files_sha256"])
    folder = OUT / "audit/trials" / tid
    gt, outcome = (read(folder / name) for name in ("ground-truth.json", "outcomes.json"))
    if (gt["decision_seal_sha256"] != decision_sha or outcome["max_start_joint_delta"] != 0. or
        gt["terminal_tick"] - outcome["withdrawn_tick"] != 45 or outcome["settle_ticks"] != 45):
        raise ValueError(f"Invalid terminal lineage for {tid}")
    bounds = {k: v for k, v in gt["usd_prim_bounds"].items() if k.split("/")[-1] not in ("LipLedge", "LipPost")}
    seat = seat_from_b_bounds(bounds)
    if (seat.floor_z_m, list(seat.lower_xy_m), list(seat.upper_xy_m)) != (
        gt["seat_geometry"]["floor_z_m"], gt["seat_geometry"]["lower_xy_m"], gt["seat_geometry"]["upper_xy_m"]
    ):
        raise ValueError(f"USD readback mismatch for {tid}")
    q = np.asarray(gt["terminal_joints"], dtype=np.float32)
    verdict = score_terminal(gt["verdict"]["root_link_state_w"], seat,
                             tip_z_m=float(tip_pose(q)[0][2]), finger_gap_m=finger_gap_m(q))
    if verdict != gt["verdict"]:
        raise ValueError(f"Terminal recomputation mismatch for {tid}")
    return verdict["status"], outcome


def physical_rows(manifest, decisions, decision_sha):
    rows = []
    jobs = confirmation(manifest)
    expected = {tid for job in jobs for tid in job["branches"].values()}
    actual = {p.parent.name for p in (OUT / "audit/attempts").glob("*/receipt.json")}
    starts = {p.parent.name for p in (OUT / "starts").glob("*/receipt.json")}
    if actual != expected or starts != {j["scene_id"] for j in jobs}:
        raise ValueError("Receipt population differs from the precommitted confirmation split")
    for job in jobs:
        verify_start(job)
        statuses, events = map(list, zip(*(read_branch(job, cmd, decision_sha) for cmd in COMMANDS), strict=True))
        scores = decisions[job["scene_id"]]
        rows.append(job | dict(status=statuses, outcomes=events, references=scores["references"],
                              seated=[cmd for cmd, s in zip(COMMANDS, statuses, strict=True) if s == "seated"],
                              seeds={s: dict(forecast=p, observed_arrival={}) for s, p in scores["seeds"].items()}))
    return rows


def add_arrival(rows):
    torch.set_num_threads(1)
    models = {seed: load_models(seed) for seed in SEEDS}
    for row in rows:
        start = OUT / "starts" / row["scene_id"]
        source = start_batch(start, row["carry_goal_pose"])
        arrival = arrival_batch([OUT / "trials" / row["branches"][str(c)] for c in COMMANDS])
        for seed, model in models.items():
            forecast, observed = score_sensors(model, source, arrival)
            row_model = row["seeds"][str(seed)]
            for method, scores in forecast.items():
                stored = row_model["forecast"][method]
                for mode in MODES:
                    np.testing.assert_array_equal(stored[mode], scores[mode])
                if stored["choices"] != choices(scores):
                    raise ValueError("Sealed selection did not reproduce")
            row_model["observed_arrival"] = {m: p | {"choices": choices(p)} for m, p in observed.items()}


def classify(rows, gate):
    """Count independent resets within each checkpoint seed."""
    success, error = gate["seated_command_mm"], gate["missed_command_mm"]
    i, j = COMMANDS.index(success), COMMANDS.index(error)
    seeds = {str(s): dict(forecast_resets=[], persisted_resets=[], rescued_resets=[]) for s in SEEDS}
    matched = []
    for r in rows:
        if r["pickup_condition"] != gate["condition"]:
            continue
        physical = r["status"][i] == "seated" and r["status"][j] != "seated" and all(
            r["outcomes"][idx]["lifted"] and r["outcomes"][idx]["arrived"] for idx in (i, j)
        )
        record = dict(scene_id=r["scene_id"], reset=r["reset"], eligible=physical, statuses=r["status"], seeds={})
        for seed, p in r["seeds"].items():
            prediction, observation = (p[k]["rvq-v3"]["choices"]["weighted"]
                                       for k in ("forecast", "observed_arrival"))
            record["seeds"][seed] = dict(forecast=prediction, observed=observation,
                                        observed_rescues=observation in r["seated"])
            if physical and prediction == error:
                seeds[seed]["forecast_resets"].append(r["reset"])
                if observation == error:
                    seeds[seed]["persisted_resets"].append(r["reset"])
                if observation in r["seated"]:
                    seeds[seed]["rescued_resets"].append(r["reset"])
        matched.append(record)
    minimum = gate["min_resets_per_seed"]
    repeat, persistent = ([int(seed) for seed, data in seeds.items() if len(data[key]) >= minimum]
                          for key in ("forecast_resets", "persisted_resets"))
    return dict(passed=len(repeat) >= gate["min_seeds"], supports_vq_first=len(persistent) >= gate["min_seeds"],
                passing_seeds=repeat, persistent_seeds=persistent, seeds=seeds, close_scenes=matched)


def score():
    manifest = verify_precommit()
    decision_sha, decisions = verify_decisions(manifest)
    rows = physical_rows(manifest, decisions, decision_sha)
    write(OUT / "scoring-issued.json", dict(decision_seal_sha256=decision_sha, split="confirmation"))
    n = sum(len(r["status"]) for r in rows)
    status = dict(Counter(s for row in rows for s in row["status"]))
    oracle = sum(bool(r["seated"]) for r in rows)
    complete = sum(event["lifted"] and event["arrived"] for row in rows for event in row["outcomes"])
    gate = manifest["gates"]["physical"]
    physical = oracle >= gate["min_oracle_scenes"] and complete >= gate["min_lift_and_arrive"]
    result = dict(scenes=rows, n_branches=n, n_oracle=oracle, lift_and_arrive=complete,
                  status=status, physical_passed=physical, scored_split="confirmation",
                  decisions_sha256=decision_sha, training_performed=False)
    if physical:
        add_arrival(rows)
        result.update(learned=summarize(rows, tuple(rows[0]["seeds"]["0"]["forecast"]), "status"),
                      references=reference_metrics(rows),
                      repeatability=classify(rows, manifest["gates"]["repeatability"]),
                      scenes_with_seat_but_constant12_misses=sum(bool(r["seated"]) and 12 not in r["seated"] for r in rows))
    verify_precommit()
    verify_decisions(manifest)
    write(OUT / "results/fixture_c.json", result)
    return result


def write_report(result, failure=None):
    title = ["# Milestone 2 · Fixture C frozen baseline", ""]
    if failure:
        report = title + ["## First failed stage", "", failure]
    else:
        report = title + [
            "Confirmation used six independent reset blocks crossed with free, close and far pickup "
            "on the archived right/near Fixture C geometry. The adaptation train, adaptation development "
            "and locked test splits remain reserved. All 54 terminal verdicts were independently recomputed "
            "from their sealed USD bounds and PhysX receipts. Inference used frozen checkpoints.", "",
            f"**Physical gate {'passed' if result['physical_passed'] else 'failed'}**. "
            f"{result['n_oracle']}/{len(result['scenes'])} scenes had a seated branch. "
            f"{result['lift_and_arrive']}/{result['n_branches']} branches lifted and arrived. "
            f"PhysX recorded {result['status'].get('partial_seat', 0)} partial seats.", "",
        ]
        if result["physical_passed"]:
            r = result["repeatability"]
            report.extend(["## Precommitted repeatability gate", "",
                           "In a qualifying close-stop reset, both +12 mm and +32 mm must lift and arrive, "
                           "+12 mm must seat, +32 mm must miss, and the model must pick +32 mm. "
                           "At least two independent resets in each of at least two seeds are required.", "",
                           f"**{'Repeatable solvable miss verified' if r['passed'] else 'Repeatability gate failed'}**. "
                           f"Forecast qualifying seeds {r['passing_seeds']}. "
                           f"Seeds with repeatable persistence after substituting observed grip {r['persistent_seeds']}.", "",
                           "| Reset | PhysX verdicts −12 / +12 / +32 | Forecast choices by seed | Observed-grip choices by seed |",
                           "|---|---|---|---|"])
            for row in sorted(r["close_scenes"], key=lambda x: x["reset"]):
                f = " / ".join(f"{v['forecast']:+d}" for v in row["seeds"].values())
                a = " / ".join(f"{v['observed']:+d}" for v in row["seeds"].values())
                report.append(f"| {row['reset']} | {' / '.join(row['statuses'])} | {f} | {a} |")
            report.extend(["", "## Branch metrics and first-pass seating", "",
                           "| Method | Input point | Ranking | Seats by seed | AUROC by seed | Brier by seed |",
                           "|---|---|---|---|---|---|"])
            for point, methods in result["learned"].items():
                for method, seeds in methods.items():
                    for mode in MODES:
                        if seeds:
                            stats = [seeds[str(s)][mode] for s in SEEDS]
                            fields = [" / ".join(str(x["seats"]) for x in stats)]
                            fields += [" / ".join(f"{x[k]:.3f}" for x in stats) for k in ("auroc", "brier")]
                            report.append(f"| {method} | {point} | {mode} | {' | '.join(fields)} |")
            for method, line in result["references"].items():
                report.append(f"| {method} | fixed or RGB rule | one-hot | {line['seats']} | "
                              f"{line['auroc']:.3f} | {line['brier']:.3f} |")
            report.extend(["", f"+12 mm missed {result['scenes_with_seat_but_constant12_misses']} oracle-solvable "
                           "scenes. This measures the room to improve over the fixed command. "
                           "Observed-grip weighting retains pre-pickup transport probabilities.", ""])
            if r["supports_vq_first"]:
                report.append("The observed-grip diagnostic supports starting with a V/Q-only repair. "
                              "The reserved splits remain sealed for a separate revision run.")
            elif r["passed"]:
                report.append("The forecast miss repeated. Inspect the same-case arrival substitutions before choosing a repair.")
            else:
                report.append("The precommitted miss did not replicate at the required frequency. Keep the reserved splits sealed.")
        report.extend(["", "Training runs performed during this milestone baseline = 0.",
                       "[Full results and receipts index](fixture_c.json) · [Precommit](../precommit.json)"])
    with (OUT / "results/REPORT.md").open("x") as stream:
        stream.write("\n".join(report) + "\n")
