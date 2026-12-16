"""Verify I-07. The portable check needs the tracked evidence and cryptography only."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226_transfer as parent
from handoff.check_v226_camera import read, serial, sha, check, signed, PANEL

REPORT = ROOT / "reports/revision-v226-refinement-20261216"
DIR = ROOT / "training/revision_v226_refinement"
MANIFEST = REPORT / "manifest.json"
PLANS = [ROOT / "plans" / f"revision-v226-refinement{s}.json" for s in ("", "-envelope", "-replay")]


def files():
    paths = [
        Path(__file__).resolve(),
        *PLANS,
        parent.MANIFEST,
        *DIR.rglob("*.py"),
        *(p for p in REPORT.rglob("*") if p.is_file() and p != MANIFEST),
    ]
    check(
        all(not p.is_symlink() and p.resolve().is_relative_to(ROOT) for p in paths),
        "Untrusted file",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def audit_changes(leader, controls, route):
    """Reconstruct paired gains, including the number of distinct source trials."""
    lookup = {(r["parent"], r["layout"], PANEL.index(r["goal"])): i for i, r in enumerate(route)}
    check(len(lookup) == len(route) == 42, "Duplicate assignment")
    for name, control in controls.items():
        comparison = leader["versus"][name]
        differences = []
        low = high = 0
        for i, (old, new, trial) in enumerate(
            zip(control["choices"], leader["choices"], route, strict=True)
        ):
            if old == new:
                continue
            actual = PANEL.index(trial["goal"])
            key = (trial["parent"], trial["layout"])
            j, k = lookup[key + (old,)], lookup[key + (new,)]
            differences.append(
                dict(
                    row=i,
                    previous=old,
                    current=new,
                    actually_executed=actual,
                    previous_match=j,
                    current_match=k,
                    proxy_difference=int(route[k]["joint"]) - int(route[j]["joint"]),
                )
            )
            # A changed choice permits two unknown binary outcomes, or one if the
            # actually assigned grasp matches either proposed command.
            possible = [
                b - a
                for a in (0, 1)
                for b in (0, 1)
                if (old != actual or a == trial["joint"]) and (new != actual or b == trial["joint"])
            ]
            low += min(possible)
            high += max(possible)
        check(
            differences == comparison["changed_rows"]
            and len(differences) == comparison["changed"]
            and comparison["identified_gain_interval"] == [low, high],
            "Unsupported benefit vs " + name,
        )


def inspect():
    def path(k):
        return REPORT / (k + ".json")

    cfg, bounds, replay = (json.loads(p.read_bytes()) for p in PLANS)
    check(
        cfg["parent"] == sha(parent.MANIFEST)
        and not any(cfg["scope"].values())
        and bounds["parent"] == replay["parent"] == sha(path("choices")),
        "Wrong parent or scope",
    )
    order = [
        "fit-scope",
        "fit-scope-02",
        *(s + str(i) for i in range(4) for s in ("support-", "training-")),
        "conditional",
        "response-scope",
        "choices",
        "bundle",
        "invocation-scope",
        "invocations",
        "commands",
    ]
    docs = {k: signed(path(k)) for k in order}
    check(
        all(docs[a]["stamp"] < docs[b]["stamp"] for a, b in zip(order, order[1:])),
        "Broken chronology",
    )
    for name in ("fit-scope-02", "response-scope", "bundle", "invocation-scope"):
        for key, h in docs[name]["files"].items():
            p = ROOT / key
            check(
                p.resolve().is_relative_to(ROOT) and p.is_file() and sha(p) == h,
                "Scope drift " + key,
            )
    for result, scope in (
        ("conditional", "fit-scope-02"),
        ("choices", "response-scope"),
        ("invocations", "invocation-scope"),
        ("commands", "invocations"),
    ):
        check(docs[result]["scope"] == sha(path(scope)), "Unbound " + result)
    start = docs["fit-scope-02"]
    old = docs["fit-scope"]
    check(
        start["budget"] == cfg["budgets"]
        and start["previous"] == cfg["parent"]
        and all(start[key] == old[key] for key in start if key not in ("files", "stamp"))
        and old["files"][str((DIR / "study.py").relative_to(ROOT))]
        == sha(REPORT / "launch-01.source.txt"),
        "Undeclared relaunch",
    )
    support = []
    for i, fold in enumerate(docs["conditional"]["folds"]):
        measured = docs[f"support-{i}"]
        fit = docs[f"training-{i}"]
        info = measured["dictionary"]
        check(
            measured["scope"] == sha(path("fit-scope-02"))
            and measured["fold"] == i
            and fit["support"] == fold["support"] == sha(path(f"support-{i}"))
            and fold["fitted"] == sha(path(f"training-{i}"))
            and fold["queries"] == start["query"]
            and sum(map(sum, info["training_counts"])) == 28
            and len(info["checks"]) == 4
            and [t["seed"] for t in fit["trace"]] == start["budget"]["seeds"],
            "Unbound fold",
        )
        for j, group in enumerate(info["checks"]):
            valid = min(group.get("archive_parents", [0]) + group.get("fit_parents", [0])) >= 2
            check(
                group["group"] == j
                and group["split"] == valid
                and info["valid"][j] == [True, valid]
                and (valid or info["indices"][j] == [info["original"]["indices"][j]] * 2),
                "Invalid support",
            )
        support.append(sum(c["split"] for c in info["checks"]))
    check(len(support) == 4, "Missing fold")
    labels = parent.REPORT / "observed-events.json"
    route = signed(labels)["route"]
    check(
        [r["slot"] for r in route] == docs["response-scope"]["slots"]
        and len(route) == 42
        and all(r["role"] == "route_fit" and type(r["joint"]) == bool for r in route),
        "Wrong roster",
    )
    m = docs["choices"]["menu"]
    results = read(path("metrics"))
    hand = read(path("grips"))
    envelope = read(path("envelope"))
    factors = read(path("factor-check"))
    check(
        results["sealed"] == hand["locked"] == envelope["choices"] == sha(path("choices"))
        and results["events"] == sha(labels)
        and results["disposition"] == "KEEP"
        and not (results["seat_authority"] or results["promotion"])
        and hand["split_counts"] == support
        and m["variants"] == cfg["arms"]
        and m["heads"] == ["bilinear", "neural"]
        and m["coarse_modes"] == ["combined", "command"],
        "Wrong task",
    )
    run, commands = docs["invocations"], docs["commands"]
    check(
        not run["physical"]
        and not commands["physical_executions"]
        and run["exact"]
        and run["error"] <= 1e-6
        and not docs["invocation-scope"]["motion"]
        and docs["invocation-scope"]["writes"] == "mock"
        and factors["decisions"] == sha(path("invocations"))
        and factors["members"] == 42 * 7 * 12
        and factors["equal_goal_sets"] == 42
        and max(factors["max_errors"].values()) <= 1e-6,
        "Wrong replay",
    )
    scored = results["heads"]["bilinear"]
    leader = scored["forecasts"]["combined"]["scene"]
    covers = envelope["heads"]["bilinear"]["combined"]

    def winner(s):
        check(len(s) == 7 and all(0 < x < 1 for x in s), "Invalid menu")
        return s.index(max(s))

    for label, table, report in (
        ("original", m["baseline"][0][0], scored["baselines"]["old_combined"]),
        ("command only", m["point"][0][1], scored["baselines"]["continuous_command"]),
        *(
            (key, t, scored["forecasts"]["combined"][key])
            for key, t in zip(m["variants"], m["scores"][0][0], strict=True)
        ),
    ):
        check([winner(z) for z in table] == report["choices"], "Decision drift " + label)
        p = [s[PANEL.index(r["goal"])] / m["survival"] for s, r in zip(table, route, strict=True)]
        brier = sum((a - r["joint"]) ** 2 for a, r in zip(p, route)) / 42
        nll = -sum(math.log(a if r["joint"] else 1 - a) for a, r in zip(p, route)) / 42
        check(
            abs(report["conditional"]["brier"] - brier) < 1e-12
            and abs(report["conditional"]["logloss"] - nll) < 1e-12,
            "Factual loss drift " + label,
        )
    for i, (decision, trial, entry, logged) in enumerate(
        zip(run["records"], route, covers["rows"], commands["items"], strict=True)
    ):
        j = decision["selected"]
        check(
            j
            == winner(decision["scores"])
            == leader["choices"][i]
            == logged["selected"]
            == entry["revised"]
            and max(
                abs(a - b)
                for a, b in zip(decision["scores"], m["scores"][0][0][-1][i], strict=True)
            )
            <= 1e-6
            and logged["slot"] == trial["slot"]
            and trial["goal"] == PANEL[logged["recorded"]]
            and logged["same_goal"] == (PANEL[j] == trial["goal"]) == (logged["commands"] > 0)
            and len(entry["margins"]) == 21,
            "Unwarranted execution credit",
        )
    controls = {
        **scored["baselines"],
        **{
            key: scored["forecasts"]["combined"][key]
            for key in ("restricted", "command", "prior", "shuffled", "uniform")
        },
    }
    audit_changes(leader, controls, route)
    compare = leader["versus"]["old_combined"]
    diffs = compare["changed_rows"]
    check(
        commands["matches"]
        == sum(t["same_goal"] for t in commands["items"])
        == leader["assigned_match"]
        and commands["commands"] == sum(t["commands"] for t in commands["items"])
        and len(diffs) == covers["original_to_scene"] == compare["changed"]
        and covers["change_weights"] == leader["versus"]["restricted"]["changed"],
        "Count drift",
    )
    return dict(
        assigned=len(route),
        parents=len({r["parent"] for r in route}),
        splits=support,
        changes_versus_command=leader["versus"]["continuous_command"]["changed"],
        changes_from_parent=len(diffs),
        changes_from_extra_inputs=covers["change_weights"],
        distinct_branch_pairs=len({(r["current_match"], r["previous_match"]) for r in diffs}),
        matches=commands["matches"],
        grasp_ticks=commands["commands"],
        new_trials=0,
        promotion=False,
        seat_authority=False,
    )


def validate(full=False):
    parent.validate()
    m = signed(MANIFEST)
    check(m["files"] == files() and m["evidence"] == inspect(), "Changed experiment")
    if full:
        from training.revision_v226_refinement import verify, inspection

        verify.verify(full=True)
        check(inspection.render() == inspection.HTML.read_bytes(), "Inspection drift")
    return dict(m["evidence"], full=full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    print(json.dumps(validate(parser.parse_args().full), sort_keys=True))
