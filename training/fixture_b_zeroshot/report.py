"""Render the final result or the first failed gate from saved evidence."""
from pathlib import Path

from .common import OUT, read
from .diagnose_archived import COMMANDS, SEEDS, table


def triple(values, fmt=""):
    return " / ".join(format(value, fmt) if value is not None else "—" for value in values)


def fresh_table(results):
    counts = results["physical"]
    oracle = counts["oracle"]
    lines = ["| Method | Point | Rank | Seats of 32 by seed | Seats of oracle by seed | AUROC | Brier | Selected partial seats |",
             "|---|---|---|---|---|---|---|---|"]
    for point, methods in results["summary"].items():
        for method, seeds in methods.items():
            if not seeds:
                continue
            for mode in ("weighted", "seat"):
                rows = [seeds[str(seed)][mode] for seed in SEEDS]
                seats = triple([r["seats"] for r in rows])
                auc = triple([r["auroc"] for r in rows], ".3f")
                brier = triple([r["brier"] for r in rows], ".3f")
                partial = triple([r["partial_seat"] for r in rows])
                lines.append(f"| {method} | {point} | {mode} | {seats} of 32 | {seats} of {oracle} | {auc} | {brier} | {partial} |")
    for method, r in results["references"].items():
        lines.append(f"| {method} | rigid selection | — | {r['seats']}/32 | {r['seats']}/{oracle} | "
                     f"{r['auroc']:.3f} | {r['brier']:.3f} | {r['partial_seat']} |")
    lines.append(f"| Executed oracle | hindsight | — | {oracle}/32 | {oracle}/{oracle} | — | — | — |")
    return lines


def cell_table(results):
    lines = ["| Fixture B cell | Oracle seats of 4 | Lift and arrive of 12 | Partial branches | v3 seats by seed | v3 median margin by seed | v3 selected partials by seed | Observed rescues by seed |",
             "|---|---|---|---|---|---|---|---|"]
    misses = results.get("misses", [])
    for cell, row in results["cells"].items():
        p = row.get("physical", row)
        m = list(row.get("methods", {}).get("rvq-v3", {}).values())
        rescues = [sum(miss["arrival_rescues"] and "/".join(miss["cell"]) == cell and miss["seed"] == s
                       for miss in misses) for s in SEEDS]
        lines.append(f"| {cell} | {p['oracle']} | {p['lift_and_arrive']} | {p['partial_seat']} | "
                     f"{triple([r['seats'] for r in m]) or '—'} | "
                     f"{triple([r['median_selected_minus_highest_unselected_nonseat'] for r in m], '.3f') or '—'} | "
                     f"{triple([r['partial_seat'] for r in m]) or '—'} | {triple(rescues) if m else '—'} |")
    return lines


def miss_table(results):
    lines = ["| Cell | Reset | Seed | Seated mm | Forecast | Observed | Attribution |",
             "|---|---|---|---|---|---|---|"]
    for r in results["misses"]:
        lines.append(f"| {'/'.join(r['cell'])} | {r['reset']} | {r['seed']} | {triple(r['seated'], '+d')} | "
                     f"{r['forecast']:+d} | {r['observed']:+d} | {r['attribution']} |")
    if not results["misses"]:
        lines.append("| — | — | — | — | — | — | No weighted forecast misses on oracle-solvable scenes |")
    lines.extend(["", "For persistent misses, the values below follow the listed command. "
                  "The closest centroid is descriptive. All centroid distances and both weighted score vectors are in fixture_b.json.", "",
                  "| Cell | Reset | Seed | mm | PhysX status | Held mm | Top y | Depth mm | Nearest A centroid | L2 | Forecast Q | Observed Q |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"])
    for miss in results["misses"]:
        for b in miss["branches"]:
            label, distance = min(b["centroid_l2"].items(), key=lambda pair: pair[1])
            vals = [triple([b[k]], fmt) for k, fmt in (("held_offset", ".2f"), ("top_y", "d"), ("depth_mm", ".2f"))]
            lines.append(f"| {'/'.join(miss['cell'])} | {miss['reset']} | {miss['seed']} | {b['command']:+d} | "
                         f"{b['status']} | {' | '.join(vals)} | {label} | {distance:.3f} | "
                         f"{b['q_forecast']:.3f} | {b['q_observed']:.3f} |")
    return lines


def write_report(result_type, *, results=None, failure=None):
    lines = ["# Milestone 1 Step 1 · Zero-shot Fixture B evaluation", ""]
    diagnosis = OUT / "diagnosis/archived_bc.json"
    if diagnosis.is_file():
        lines.extend(["## Stage 0 · Archived Fixtures B and C", "", *table(read(diagnosis)), "",
                      "The published original counts reproduced exactly and the archived oracles were 11/16 and 6/6. "
                      "These outcomes use blind visual labels. [Archived diagnosis](../diagnosis/DIAGNOSIS.md)", ""])
    if results is None:
        lines.extend(["## First failed gate", "", failure or "The stage failed without an error message."])
    else:
        counts = results["physical"]
        lines.extend(["## Stage 4 · Fresh Fixture B", "",
                      f"{counts['oracle']}/32 scenes had an executed seated branch. There were "
                      f"{counts['lift']}/96 lifts, {counts['arrive']}/96 arrivals and "
                      f"{counts['lift_and_arrive']}/96 branches that both lifted and arrived. "
                      f"PhysX classified {counts['partial_seat']} branches as partial seats.", ""])
        if results["physical_support"]:
            lines.extend([*fresh_table(results), "",
                          "Seed sequences are 0 / 1 / 2. Observed-arrival weighting retains forecast transport "
                          "probabilities and substitutes the observed R code. Constants and RGB rules use "
                          "one-hot action selections for branch metrics.", ""])
        lines.extend(["## Eight-cell breakdown", "", *cell_table(results), ""])
        if results["physical_support"]:
            lines.extend(["## rvq-v3 weighted forecast misses", "", *miss_table(results), "",
                          "A rescue following the grip-code substitution implicates the grip forecast for that "
                          "decision. Persistent misses can reflect reader distribution shift or the V/Q scoring path. "
                          "Distances and Q scores support diagnosis of these possibilities.", ""])
        lines.extend(["## Routing", ""])
        if result_type == "physical":
            lines.append("**Physically inconclusive.** The fresh cohort requires at least 16/32 oracle-solvable "
                         "scenes and 90/96 branches that both lift and arrive. Analysis stopped at the physical support "
                         "gate. The precommitted resets were used once.")
        else:
            routing = results["routing"]
            for seed, row in routing["seeds"].items():
                misses = [name.replace("_", " ") for name, ok in row["criteria"].items() if not ok]
                lines.append(f"- Seed {seed} seated {row['seats']}/{counts['oracle']} "
                             f"(minimum {routing['required_seats']}) at Brier {row['brier']:.4f}. "
                             + ("Failed " + ", ".join(misses) + "." if misses else "Passed all routing criteria."))
            lines.append("")
            if result_type == "routing":
                failing = sorted({"/".join(m["cell"]) for m in results["misses"]})
                lines.extend(["**Milestone 1 Step 1 = Diagnostic Complete (Multi-Geometry Pool B Needed).**",
                              "**Proceed to Milestone 1 Step 2 (Multi-Geometry Pool B).**",
                              "Oracle-solvable weighted forecast misses occurred in "
                              + (", ".join(failing) if failing else "zero cells") + ".",
                              "The run stopped at the routing gate before Stage 5 pytest."])
            elif result_type == "passed":
                lines.extend(["**Milestone 1 (Option A — In-Family Zero-Shot Transfer) PASSED.**",
                              "**Proceed to Milestone 2 (Fixture C revision).**",
                              "Stage 5 pytest passed. [Test log](pytest.log)"])
            else:
                lines.extend(["**Stage 5 verification failed.**", failure or "", "[Test log](pytest.log)"])
        lines.extend(["", "[Full fresh results](fixture_b.json)"])
    path = OUT / "results/REPORT.md"
    with path.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
