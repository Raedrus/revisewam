"""Verify the I-06 signed package, chronology, corrections and recorded control boundaries."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226_camera as prev
from handoff.check_v226_camera import read, serial, sha, check, signed, PANEL

REPORT = ROOT / "reports/revision-v226-transfer-20261216"
DIR = ROOT / "training/revision_v226_transfer"
MANIFEST = REPORT / "manifest.json"
PLAN = ROOT / "plans/revision-v226-transfer.json"
FOLLOW = ROOT / "plans/revision-v226-transfer-replay.json"


def files():
    items = [
        Path(__file__).resolve(),
        PLAN,
        FOLLOW,
        prev.SEAL,
        *DIR.rglob("*.py"),
        *(p for p in REPORT.rglob("*") if p.is_file() and p != MANIFEST),
    ]
    check(
        all(p.resolve().is_relative_to(ROOT) and not p.is_symlink() for p in items),
        "Untrusted package",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(items)}


def inspect():
    cfg = json.loads(PLAN.read_bytes())
    check(
        cfg["parent"] == sha(prev.SEAL)
        and not any(cfg["scope"].values())
        and not any(json.loads(FOLLOW.read_bytes())["permission"].values()),
        "Changed permission",
    )

    def file(k):
        return REPORT / (k + ".json")

    order = (
        "registration",
        "reset",
        "reader-scope",
        "readers",
        "pickup-scope",
        *[f"pickup-fit-{k}" for k in range(4)],
        "predicted-holds",
        "before-scope",
        "before",
        "arrival-scope",
        "arrival",
        "before-crossings",
        "observed-events",
        "runtime-weights",
        "invocation-scope",
        "invocations",
        "commands",
    )
    notes = {k: signed(file(k)) for k in order}
    check(
        all(notes[a]["stamp"] < notes[b]["stamp"] for a, b in zip(order, order[1:])),
        "Inconsistent evidence timing",
    )
    roles = notes["registration"]["cohorts"]
    check(
        {k: len(v) for k, v in roles.items()} == {"B_old_fit": 56, "A_fit": 28, "route_fit": 42}
        and notes["registration"]["goals"] == PANEL,
        "Incomplete role census",
    )
    known = set()
    for key, rows in roles.items():
        parents = {r["parent"] for r in rows}
        check(not known & parents and all(r["role"] == key for r in rows), "Role overlap")
        known.update(parents)
    check(len(known) == 11, "Wrong number of parent groups")
    slots = [r["slot"] for r in roles["route_fit"]]
    actual = notes["observed-events"]["route"]
    check(
        len(set(slots)) == 42
        and slots
        == notes["before-scope"]["queries"]
        == [r["slot"] for r in notes["arrival"]["observations"]]
        == [r["slot"] for r in actual],
        "Changed roster",
    )
    check(
        notes["reset"]["registration"] == sha(file("registration"))
        and len(notes["reset"]["records"]) == 70
        and all(x["usable"] for x in notes["reset"]["records"]),
        "Missing reset sensor",
    )
    for name, scope in (
        ("readers", "reader-scope"),
        ("predicted-holds", "pickup-scope"),
        ("before", "before-scope"),
        ("arrival", "arrival-scope"),
        ("invocations", "invocation-scope"),
    ):
        check(notes[name]["scope"] == sha(file(scope)), "Detached " + name)
    for i in range(4):
        report = notes[f"pickup-fit-{i}"]
        parent = notes["readers"]["models"][i]
        check(
            parent["state"] == signed(prev.FIT / f"fold-{i}.json")["state"]
            and report["reader"] == parent["hand"]
            and notes["predicted-holds"]["forecasts"][i]["fit"] == sha(file(f"pickup-fit-{i}"))
            and report["scope"] == sha(file("pickup-scope")),
            "Changed representation or input",
        )
        trace = report["trace"]
        check(
            [x["seed"] for x in trace["seeds"]] == cfg["budget"]["seeds"]
            and len(trace["basis"]["parents"]) == 4
            and min(trace["basis"]["parents"]) >= 2
            and sum(trace["cells"]) == 28
            and trace["admitted"] == [7] * 4,
            "Unsupported grip dictionary",
        )
    metrics = read(file("measurements"))
    revised = read(file("corrected-reset-metrics"))
    tie = read(file("arithmetic"))
    check(
        sha(file("measurements"))
        == json.loads(FOLLOW.read_bytes())["parent"]
        == revised["original"]
        and revised["corrected"] == sha(file("arithmetic"))
        and metrics["after"] == sha(file("arrival"))
        and metrics["before"] == tie["previous"] == sha(file("before"))
        and metrics["events"] == sha(file("observed-events"))
        and not (metrics["seating"] or metrics["motion"] or metrics["revision"]),
        "Wrong report attribution",
    )
    sensors = metrics["post"]["bilinear"]["joint"]

    def outcomes(a, b):
        return a["joint"] != b["joint"] and a["layout"] == b["layout"]

    discordant = [(a, b) for a, b in combinations(actual, 2) if outcomes(a, b)]
    common = [
        (a, b) for a, b in discordant if a["goal"] == b["goal"] and a["parent"] != b["parent"]
    ]
    within = [
        (a, b) for a, b in discordant if a["goal"] != b["goal"] and a["parent"] == b["parent"]
    ]
    check(
        len(common) == sensors["repeats"]["discordant"]
        and len(within) == sensors["across"]["discordant"]
        and sensors["secondary"]["pairs"] == 168,
        "Changed diagnostic denominator",
    )
    primary = revised["reset"]["four"]["bilinear"]["combined"]
    check(
        tie["primary_changed"] == 0
        and tie["by_head"]["bilinear"] == 0
        and sum(tie["by_head"].values()) == tie["changed"]
        and tie["max_abs"] < 1e-14,
        "Undeclared change",
    )
    records = notes["invocations"]
    readback = notes["commands"]
    check(
        readback["decisions"] == sha(file("invocations"))
        and readback["events"] == sha(file("observed-events"))
        and readback["new_executions"] == 0
        and not records["physical"]
        and records["exact_choices"]
        and records["max_score_error"] <= 1e-6,
        "Invalid command claim",
    )
    for r, e, u, j in zip(
        records["records"], actual, readback["items"], primary["choice"]["choices"], strict=True
    ):
        check(
            r["selected"] == u["selected"] == j == r["scores"].index(max(r["scores"]))
            and e["slot"] == u["slot"]
            and e["goal"] == PANEL[u["recorded"]]
            and u["same_goal"] == (e["goal"] == PANEL[j]) == (u["commands"] > 0),
            "Unmatched command credit",
        )
    check(
        readback["ticks"] == sum(r["commands"] for r in readback["items"])
        and readback["matched"] == sum(r["same_goal"] for r in readback["items"]),
        "Command census",
    )
    return dict(
        practice=len(actual),
        independent_route_parents=len({r["parent"] for r in actual}),
        different_command_pairs=len(within),
        same_command_pairs=len(common),
        mock_invocations=len(records["records"]),
        matched=readback["matched"],
        grasp_ticks=readback["ticks"],
        new_trials=0,
        updates=0,
        seat_authority=False,
    )


def validate(full=False):
    prev.validate()
    m = signed(MANIFEST)
    check(m["files"] == files() and m["evidence"] == inspect(), "Inventory changed")
    if full:
        from training.revision_v226_transfer import verify, rescore, inspection

        verify.validate(full=True)
        check(
            serial(rescore.audit()) == rescore.FILE.read_bytes(), "Corrected measurements changed"
        )
        check(inspection.render() == inspection.HTML.read_bytes(), "Inspection drift")
    return dict(m["evidence"], full=full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    print(json.dumps(validate(p.parse_args().full), sort_keys=True))
