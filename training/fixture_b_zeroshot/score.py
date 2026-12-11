"""Join sealed choices and evaluator-only terminal labels, then apply routing."""
from collections import Counter, defaultdict
import math

import numpy as np
import torch

from training.world_model.metrics import auroc, brier_score

from .common import OUT, ROOT, read, verify_branch, verify_decisions, verify_start, write
from .diagnose_archived import (
    ARCHIVED_METHODS, COMMANDS, MODES, SEEDS, arrival_batch, choices, load_models,
    score_sensors, start_batch, summarize,
)
from .protocol import CELLS, verify_precommit

CONSTANTS = {f"constant_{cmd}": cmd for cmd in COMMANDS}
REFERENCES = ("rigid", "gap_aware")
STATES = {"seated", "partial_seat", "failed"}
STRICT = ("original", "no_grip_ablation", "direct_rgb_ranker")


def observed_rows(manifest):
    decision_hash, decisions = verify_decisions(manifest)
    rows = []
    tids = set()
    for job in manifest["scenes"]:
        ident = job["scene_id"]
        verify_start(ident)
        status, outcomes = [], []
        for cmd in COMMANDS:
            tid = job["branches"][str(cmd)]
            verify_branch(ident, tid, cmd, decision_hash)
            tids.add(tid)
            audit = OUT / "audit/trials" / tid
            gt = read(audit / "ground-truth.json")
            outcome = read(audit / "outcomes.json")
            if gt["decision_seal_sha256"] != decision_hash or gt["verdict"]["status"] not in STATES:
                raise ValueError(f"Invalid ground truth lineage or label for {tid}")
            if gt["terminal_tick"] - outcome["withdrawn_tick"] != 45 or outcome["settle_ticks"] != 45:
                raise ValueError(f"Terminal score was not taken 45 ticks after withdrawal for {tid}")
            status.append(gt["verdict"]["status"])
            outcomes.append(outcome)
        rows.append(job | {"status": status, "outcomes": outcomes, "seeds": {},
                    "seated_commands": [cmd for cmd, label in zip(COMMANDS, status, strict=True) if label == "seated"],
                    "references": decisions["scenes"][ident]["references"]})
        for seed in SEEDS:
            forecast = decisions["scenes"][ident]["seeds"][str(seed)]
            if any(choices(probs) != probs["choices"] for probs in forecast.values()):
                raise ValueError(f"Inconsistent sealed argmax in {ident}, seed {seed}")
            rows[-1]["seeds"][str(seed)] = {"forecast": forecast, "observed_arrival": {}}
    if len(tids) != 96 or set(p.name for p in (OUT / "audit/attempts").iterdir()) != tids:
        raise ValueError("Branch receipt population differs from the sealed cohort")
    return rows


def cell_key(row):
    return row["side"], row["lip"], row["pickup_condition"]


def physical(rows):
    return dict(
        oracle=sum(bool(r["seated_commands"]) for r in rows),
        lift=sum(o["lifted"] for r in rows for o in r["outcomes"]),
        arrive=sum(o["arrived"] for r in rows for o in r["outcomes"]),
        lift_and_arrive=sum(o["lifted"] and o["arrived"] for r in rows for o in r["outcomes"]),
        terminal_status=dict(Counter(k for r in rows for k in r["status"])),
        partial_seat=sum(s == "partial_seat" for r in rows for s in r["status"]),
    )


def reference_metrics(rows):
    metrics = {}
    y = [int(s == "seated") for r in rows for s in r["status"]]
    for name in (*CONSTANTS, *REFERENCES):
        votes = [CONSTANTS[name] if name in CONSTANTS else r["references"][name] for r in rows]
        probabilities = [int(c == chosen) for chosen in votes for c in COMMANDS]
        chosen_status = [r["status"][COMMANDS.index(c)] for r, c in zip(rows, votes, strict=True)]
        metrics[name] = dict(seats=chosen_status.count("seated"), partial_seat=chosen_status.count("partial_seat"),
                             auroc=auroc(y, probabilities), brier=brier_score(y, probabilities),
                             probability_convention="one-hot command selection")
    return metrics


def add_arrival(rows, models):
    for row in rows:
        start = OUT / "starts" / row["scene_id"]
        batch = start_batch(start, row["carry_goal_pose"])
        arrival = arrival_batch([OUT / "trials" / row["branches"][str(cmd)] for cmd in COMMANDS])
        for seed, model in models.items():
            fresh, observed = score_sensors(model, batch, arrival)
            data = row["seeds"][str(seed)]
            for name, modes in fresh.items():
                for mode in MODES:
                    np.testing.assert_array_equal(modes[mode], data["forecast"][name][mode])
            data["observed_arrival"] = {m: p | {"choices": choices(p)} for m, p in observed.items()}


@torch.inference_mode()
def centroids(models):
    """Read the frozen v3 prepared-hold training folds using only arrival sensors."""
    output = ROOT / "outputs"
    v3 = output / "breakaway-hold-repair-v3"
    split = read(v3 / "splits.json")
    groups = defaultdict(list)
    for fold, folder in (("deep_train", v3 / "deep_train"),
                         ("v2_extra_train", output / "breakaway-hold-repair-v2/extra_train")):
        jobs = [j for session in read(folder / "audit/jobs.json") for j in session["jobs"]]
        eligible = set(split[fold])
        if {j["trial_id"] for j in jobs} != eligible:
            raise ValueError(f"Fixture A centroid membership mismatch for {fold}")
        for j in jobs:
            groups[f"{fold}/{j['setting']}/{j['grasp_offset_mm']:+d}"].append(folder / "trials" / j["trial_id"])
    batch = {key: arrival_batch(dirs) for key, dirs in groups.items()}
    return {str(seed): {label: dict(count=len(groups[label]), code=method["rvq-v3"][1](*pair).mean(0).tolist())
                        for label, pair in batch.items()} for seed, (_, method) in models.items()}


def attribution(rows, refs):
    misses = []
    for row in rows:
        if not row["seated_commands"]:
            continue
        for seed, points in row["seeds"].items():
            forecast, observed = (points[p]["rvq-v3"] for p in ("forecast", "observed_arrival"))
            f, a = (p["choices"]["weighted"] for p in (forecast, observed))
            if f in row["seated_commands"]:
                continue
            rescued = a in row["seated_commands"]
            details = []
            if not rescued:
                for i, cmd in enumerate(COMMANDS):
                    measures = row["outcomes"][i]
                    distances = {name: float(np.linalg.norm(np.subtract(observed["r_code"][i], ref["code"])))
                                 for name, ref in refs[seed].items()}
                    details.append(dict(command=cmd, status=row["status"][i], held_offset=measures["held_offset"],
                        top_y=measures["top_y"], depth_mm=measures["depth_mm"], centroid_l2=distances,
                        q_forecast=forecast["seat"][i], q_observed=observed["seat"][i],
                        weighted_forecast=forecast["weighted"][i], weighted_observed=observed["weighted"][i]))
            misses.append(dict(scene_id=row["scene_id"], cell=cell_key(row), reset=row["reset"], seed=int(seed),
                               forecast=f, observed=a, seated=row["seated_commands"], arrival_rescues=rescued,
                               attribution="consistent with upstream grip forecasting error" if rescued else
                                   "miss persists with observed grip; inspect reader distances and seating probabilities",
                               branches=details))
    return misses


def cell_stats(rows, methods):
    result = {}
    for side, lip, condition, _ in CELLS:
        key = side, lip, condition
        cells = [r for r in rows if cell_key(r) == key]
        stats = {"physical": physical(cells), "methods": {}, "references": reference_metrics(cells)}
        for method in methods:
            stats["methods"][method] = {}
            for seed in SEEDS:
                hits = partial = 0
                margins = []
                for row in cells:
                    vals = row["seeds"][str(seed)]["forecast"][method]
                    chosen = COMMANDS.index(vals["choices"]["weighted"])
                    hits += row["status"][chosen] == "seated"
                    partial += row["status"][chosen] == "partial_seat"
                    missed = [p for i, p in enumerate(vals["weighted"]) if i != chosen and row["status"][i] != "seated"]
                    if missed:
                        margins.append(vals["weighted"][chosen] - max(missed))
                stats["methods"][method][str(seed)] = dict(seats=hits, partial_seat=partial,
                    median_selected_minus_highest_unselected_nonseat=float(np.median(margins)) if margins else None,
                    n_margins=len(margins))
        result["/".join(key)] = stats
    return result


def route(summary, references, counts, thresholds):
    required = math.ceil(thresholds["oracle_fraction"] * counts["oracle"])
    forecast = summary["forecast"]
    checks = {}
    for seed in map(str, SEEDS):
        rows = {name: seeds[seed]["weighted"] for name, seeds in forecast.items()}
        result = rows["rvq-v3"]
        seats, brier = (result[k] for k in ("seats", "brier"))
        criteria = {"oracle_fraction": seats >= required,
                    **{f"beats_{m}": seats > rows[m]["seats"] for m in STRICT},
                    **{f"beats_{k}": seats > references[k]["seats"] for k in CONSTANTS},
                    "matches_joint": seats >= rows["joint_finetune"]["seats"],
                    "brier_ceiling": brier <= thresholds["maximum_brier"],
                    "brier_beats_original": brier < rows["original"]["brier"],
                    "brier_beats_joint": brier < rows["joint_finetune"]["brier"]}
        checks[seed] = dict(passed=all(criteria.values()), seats=seats, brier=brier, criteria=criteria)
    passing = [int(seed) for seed, result in checks.items() if result["passed"]]
    return dict(passed=len(passing) >= thresholds["passing_seeds"], required_seats=required,
                passing_seeds=passing, seeds=checks)


def main():
    from .report import write_report

    manifest = verify_precommit()
    rows = observed_rows(manifest)
    write(OUT / "scoring-issued.json", {"issued": True, "decision_seal_sha256": verify_decisions(manifest)[0]})
    counts = physical(rows)
    t = manifest["thresholds"]
    results = dict(physical=counts, physical_support=(counts["oracle"] >= t["minimum_oracle"] and
                   counts["lift_and_arrive"] >= t["minimum_lift_and_arrive"]), scenes=rows)
    if not results["physical_support"]:
        results["cells"] = {"/".join((side, lip, condition)): physical(
            [r for r in rows if cell_key(r) == (side, lip, condition)]) for side, lip, condition, _ in CELLS}
        write(OUT / "results/fixture_b.json", results)
        write_report("physical", results=results)
        return 2
    torch.set_num_threads(1)
    models = {seed: load_models(seed) for seed in SEEDS}
    add_arrival(rows, models)
    methods = tuple(rows[0]["seeds"]["0"]["forecast"])
    summary = summarize(rows, methods, "status")
    refs = reference_metrics(rows)
    cells = cell_stats(rows, methods)
    cluster = centroids(models)
    results.update(summary=summary, references=refs, cells=cells, fixture_a_centroids=cluster,
                   misses=attribution(rows, cluster), routing=route(summary, refs, counts, t))
    for point in ("forecast", "observed_arrival"):
        for method in methods if point == "forecast" else ARCHIVED_METHODS:
            for seed in map(str, SEEDS):
                for mode in MODES:
                    selected = [r["status"][COMMANDS.index(r["seeds"][seed][point][method]["choices"][mode])] for r in rows]
                    summary[point][method][seed][mode].update(partial_seat=selected.count("partial_seat"),
                                                               n_scenes=len(rows), n_oracle=counts["oracle"])
    write(OUT / "results/fixture_b.json", results)
    if not results["routing"]["passed"]:
        write_report("routing", results=results)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
