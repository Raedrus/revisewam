"""I-08 crossover audit. Portable verification or local full recomputation. No motion."""

from pathlib import Path
from itertools import product
import argparse, json, sys, math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226_refinement as prior
from handoff.check_v226_camera import check, read, sha, serial, signed, KEY, PANEL

DIR = ROOT / "training/revision_v226_support"
REPORT = ROOT / "reports/revision-v226-support-20261216"
MANIFEST = REPORT / "manifest.json"
PLANS = [ROOT / "plans" / f"revision-v226-support{x}.json" for x in ("", "-analysis", "-recovery")]
CAM = ROOT / "reports/revision-v226-camera-20261216"
FAMILIES = ("free", "flat2")
RACKS = ("IO", "OI")


def files():
    paths = [
        *PLANS,
        ROOT / "plans/revision-v226-support-visibility.json",
        prior.MANIFEST,
        Path(__file__).resolve(),
        *DIR.rglob("*.py"),
        *(p for p in REPORT.rglob("*") if p.is_file() and p != MANIFEST),
    ]
    check(
        all(p.resolve().is_relative_to(ROOT) and not p.is_symlink() for p in paths),
        "Untrusted file",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def at(name):
    return REPORT / (name + ".json")


def stamp(raw):
    check(type(raw["stamp"]) is int and raw["stamp"] > 0, "Missing lock")
    return raw["stamp"]


def evidence(path):
    data = read(path)
    KEY.verify(bytes.fromhex(data.pop("signature")), serial(data))
    return data


def chain(kind, scope, head, issued, items, sig):
    data = serial(
        dict(schema="rw22-v1", kind=kind, plan=scope, parent=head, issued=issued, rows=items)
    )
    signature = bytes.fromhex(sig)
    KEY.verify(signature, data)
    return sha(data + signature)


def crossover():
    cfg, analysis, recovery = [json.loads(p.read_bytes()) for p in PLANS]
    reg = read(at("assignments"))
    rows = reg["rows"]
    a = read(at("v226-support-allocation"))
    early = signed(at("prediction-scope"))
    later = signed(at("analysis-scope"))
    check(
        cfg["previous"] == sha(prior.MANIFEST)
        and cfg["history"] == a["parent"] == read(CAM / "lineage.json")["head"]
        and a["bundle"] == sha(at("assignments"))
        and a["plan"] == sha(PLANS[0])
        and a["rows"] == sha(serial(rows))
        and a["scope"] == sha(serial([a["plan"], a["rows"]]))
        and cfg["panel_mm"] == PANEL
        and cfg["gap"] is None
        and not any(cfg["forbidden"].values()),
        "Registration drift",
    )
    check(
        analysis["allocation"] == recovery["parent"] == sha(at("v226-support-allocation"))
        and analysis["prediction_scope"] == recovery["readout"] == sha(at("prediction-scope"))
        and a["created"] < stamp(early) < stamp(later)
        and max(map(max, early["errors"])) <= 1e-5,
        "Wrong readout lineage",
    )
    for code in (early["scope"]["files"], later["files"]):
        for path, h in code.items():
            p = ROOT / path
            check(p.resolve().is_relative_to(ROOT) and sha(p) == h, "Source drift " + path)
    check(
        len(rows) == len({r["slot"] for r in rows}) == 112
        and {(r["ordinal"], r["layout"], r["mode"], r["repeat"], tuple(r["goal"])) for r in rows}
        == set(product(range(2), RACKS, FAMILIES, range(2), map(tuple, PANEL))),
        "Incomplete comparison",
    )
    identities = {}
    alloc = []
    for i, r in enumerate(rows):
        key = (r["group"], tuple(r["jitter"]))
        check(
            r["role"] == "intervention_test"
            and r["gap"] is None
            and r["arm"] == "P1"
            and r["batch"] == i // 28
            and cfg["batches"][r["batch"]] == r["layout"]
            and r["repeat"] == i // 56
            and identities.setdefault(r["ordinal"], key) == key,
            "Changed trial",
        )
        alloc.append(
            dict(
                slot=r["slot"],
                parent=r["group"],
                role=r["role"],
                lane="route",
                cycle=cfg["id"],
                bundle=a["bundle"],
                preparation=sha(serial(r["jitter"])),
            )
        )
    check(
        len(set(identities.values())) == 2
        and a["allocations"] == alloc
        and chain("allocation", a["scope"], a["parent"], a["created"], alloc, a["signature"])
        == a["root"],
        "Unpinned parent",
    )
    return a, rows


def ledger(a, rows):
    record = evidence(at("v226-support-sources"))
    links = signed(at("lineage"))
    check(
        record["allocation"] == sha(at("v226-support-allocation")) == links["authority"]
        and links["source"] == sha(at("v226-support-sources"))
        and links["previous"] == a["parent"]
        and links["role"] == "intervention_test"
        and links["use"] == "screen"
        and links["retired"] == 2,
        "Different role or usage",
    )
    head = a["root"]
    prior_issue = previous_finish = a["created"]
    episodes = []
    interruptions = []
    for i, (recording, r) in enumerate(zip(record["records"], rows, strict=True)):
        src = recording["source"]
        check(
            prior_issue < stamp(recording)
            and previous_finish < src["begun"] < src["finished"] < stamp(recording)
            and r["slot"] == src["slot"]
            and src["state"] in ("complete", "interrupted"),
            "Noncausal record",
        )
        head = chain("source", a["scope"], head, stamp(recording), [src], recording["signature"])
        prior_issue = stamp(recording)
        previous_finish = src["finished"]
        if src["state"] == "interrupted":
            path = REPORT / "interruptions" / f"{i:03d}.json"
            x = signed(path)
            check(
                src["payload"] == sha(path)
                and x["index"] == i
                and x["slot"] == r["slot"]
                and not (x["completed"] or x["retry"])
                and x["prefix"] == [s["payload"] for s in episodes]
                and stamp(x) == src["finished"],
                "Lost interruption",
            )
            interruptions.append(i)
        episodes.append(src)
    if record["pairs"]:
        resolution = record["distinct"]
        blob = serial(
            dict(
                schema="rw22-v1",
                kind="distinct",
                plan=a["scope"],
                parent=head,
                issued=stamp(resolution),
                pairs=record["pairs"],
            )
        )
        sign = bytes.fromhex(resolution["signature"])
        KEY.verify(sign, blob)
        head = sha(blob + sign)
    check(
        head == record["head"] == links["head"]
        and 40 in interruptions == links["interrupted"]
        and links["verdict"] == "INCOMPLETE",
        "Unreported gap",
    )
    return episodes, interruptions


def companions(rows, result, line):
    audit = signed(at("input-audit"))
    x = audit["report"]
    check(
        stamp(audit) > stamp(result)
        and x["analysis"] == sha(at("results"))
        and x["pre"] == sha(at("forecasts"))
        and x["visibility"] == sha(at("visibility"))
        and x["checked_goals"] == 7 * sum(t["known"] for t in signed(at("forecasts"))["records"])
        and x["same_goal_bytes"] == x["checked_goals"],
        "Changed RGB input audit",
    )
    scope = signed(at("visibility-scope"))
    analysis = signed(at("visibility"))
    check(
        stamp(scope) < stamp(line) < stamp(result) < stamp(analysis)
        and analysis["report"]["scope"] == sha(at("visibility-scope"))
        and analysis["report"]["results"] == sha(at("results")),
        "Unbound secondary analysis",
    )
    for key, value in scope["files"].items():
        check(
            (ROOT / key).resolve().is_relative_to(ROOT) and sha(ROOT / key) == value, "Code changed"
        )
    body = analysis["report"]
    shifts = result["results"]["predictions"]["shifts"]
    check(
        [record["indices"] for record in shifts] == [r["indices"] for r in body["rows"]]
        and len(shifts) == body["total"]["n"],
        "Crossed comparison denominator changed",
    )
    check(sha(REPORT / "paired-grasps.mp4") == read(at("video"))["sha"], "Video mismatch")
    film = read(at("video"))
    check(
        film["source"] == sha(at("hand-measurements"))
        and not film["placement"]
        and film["trials"] == 14
        and [m["goal"] for m in film["clips"]] == PANEL,
        "Incomplete video or incorrect action",
    )
    check(
        [s for m in film["clips"] for s in m["slots"]]
        == [
            next(
                r["slot"]
                for r in rows
                if r["ordinal"] == 0
                and r["layout"] == "IO"
                and r["repeat"] == 0
                and r["goal"] == goal
                and r["mode"] == f
            )
            for goal, f in product(PANEL, FAMILIES)
        ],
        "Wrong video roster",
    )
    budget = read(at("capacity"))
    check(
        budget["head"] == line["head"] and budget["retired"] == 2 and budget["recent"] == 91,
        "Unaccounted reset history",
    )


def inspect():
    import struct
    from collections import defaultdict

    a, rows = crossover()
    episodes, gaps = ledger(a, rows)
    line = signed(at("lineage"))
    run = signed(at("forecasts"))
    measured = signed(at("hand-measurements"))
    motors = signed(at("motor-replay"))
    result = signed(at("results"))
    report = result["results"]
    companions(rows, result, line)
    check(
        sha(at("analysis-scope")) == measured["scope"] == motors["lock"]
        and stamp(signed(at("analysis-scope")))
        < stamp(line)
        < stamp(run)
        < stamp(measured)
        < stamp(result)
        and stamp(run) < stamp(motors)
        and run["scope"] == sha(at("prediction-scope"))
        and run["precedent"] == sha(at("lineage"))
        and measured["forecasts"]
        == motors["prediction"]
        == report["forecasts"]
        == sha(at("forecasts"))
        and report["observations"] == sha(at("hand-measurements"))
        and report["assignment"] == sha(at("v226-support-allocation")),
        "Unsigned or premature scoring",
    )
    check(
        report["verdict"] == "INCOMPLETE"
        and not (report["placements"] or report["autonomous_credit"] or report["promotion"])
        and report["parents"] == 2
        and report["census"]["n"] == 112,
        "Scope overreach",
    )
    totals = defaultdict(int)
    binary = (REPORT / "forecasts.bin").read_bytes()
    values = struct.Struct("<1344d")
    check(
        len(binary) == values.size * sum(t["known"] for t in run["records"]),
        "Missing or surplus predictions",
    )
    cursor = 0
    errors = []
    base = None
    for i, (entry, src, pre, post, motor) in enumerate(
        zip(rows, episodes, run["records"], measured["observations"], motors["rows"], strict=True)
    ):
        check(
            entry["slot"] == src["slot"] == pre["slot"] == post["slot"] == motor["slot"]
            and entry["goal"] == PANEL[post["index"]],
            "Substituted intervention",
        )
        if pre["known"]:
            chunk = binary[cursor : cursor + values.size]
            cursor += values.size
            check(
                sha(chunk) == pre["forecast"]
                and len(pre["goals"]) == 7
                and len(set(pre["goals"])) == 7,
                "Wrong forecast or intent",
            )
            raw = values.unpack(chunk)
            cmd = [raw[z * 112 + v] for z in range(12) for v in range(28)]
            if base is None:
                base = cmd
            check(base == cmd and all(math.isfinite(x) for x in raw), "Command-only drift")
        else:
            check(sha(b"") == pre["forecast"] and not pre["goals"], "Unexpected missing prediction")
        if i in gaps:
            check(
                post["status"] == "interrupted"
                and post["hand"] is None
                and post["interruption"] == src["payload"]
                and not (post["exact"] or post["accepted"] or motor["calls"])
                and motor["interrupted"],
                "Attempt manufactured",
            )
            continue
        check(
            post["seal"] == motor["seal"] == src["payload"]
            and post["goal"] == motor["goal"]
            and post["exact"] == (pre["known"] and pre["goals"][post["index"]] == motor["goal"])
            and motor["calls"] == motor["grasp"] + motor["carry"] + motor["vetoed"],
            "Actor receipt drift",
        )
        for k in ("calls", "grasp", "carry", "vetoed"):
            totals[k] += motor[k]
        if post["accepted"] and post["exact"]:
            # Independently read the 4x3x4x7x4 little-endian forecast. Only the executed branch is observable.
            arm = []
            for j in range(4):
                terms = []
                for f in range(4):
                    for d in range(4):
                        mean = (
                            sum(
                                raw[((f * 3 + s) * 4 + j) * 28 + post["index"] * 4 + d]
                                for s in range(3)
                            )
                            / 3
                        )
                        terms.append((mean - post["hand"]["codes"][f][d]) ** 2)
                arm.append(sum(terms) / 16)
            errors.append(arm)
    check(motors["counts"] == totals, "Motor count drift")
    primary = report["predictions"]["primary"]["total"]
    names = signed(at("prediction-scope"))["scope"]["arms"]
    check(
        len(errors) == primary["n"] and names == ["command", "combined", "coarse", "refined"],
        "Prediction cohort drift",
    )
    if errors:
        for name, loss in zip(names, zip(*errors), strict=True):
            check(
                abs(sum(loss) / len(errors) - primary["scores"][name]) < 1e-10,
                "Forecast error discrepancy",
            )
    missing = set(gaps)
    blocks = report["blocks"]
    check(
        len(blocks) == 28 and sorted(i for b in blocks for i in b["indices"]) == list(range(112)),
        "Changed comparisons",
    )
    directions = defaultdict(list)
    for b in blocks:
        ids = b["indices"]
        check(
            [(rows[i]["mode"], rows[i]["repeat"]) for i in ids] == list(product(FAMILIES, range(2)))
            and all(
                (rows[i]["goal"], rows[i]["layout"], rows[i]["ordinal"])
                == (b["goal"], b["layout"], b["parent"])
                for i in ids
            ),
            "Changed pairing",
        )
        if missing.intersection(ids):
            check(
                not (b["accepted"] or b["match"]["eligible"] or any(b["fields"].values())),
                "Interrupted contrast",
            )
            continue
        visits = [measured["observations"][i] for i in ids]
        if all(v["hand"] and v["hand"]["optical"] for v in visits):
            h = [v["hand"]["optical"]["centre_mm"][2] for v in visits]
            direction = (
                1 if min(h[2:]) - max(h[:2]) >= 1 else -1 if min(h[:2]) - max(h[2:]) >= 1 else 0
            )
            check(b["fields"]["z"]["nominal"]["sign"] == direction, "False separation")
            if b["match"]["eligible"] and all(v["accepted"] for v in visits):
                directions[(b["layout"], tuple(b["goal"]))].append(direction)
        else:
            check(b["fields"]["z"] is None, "Missing pose treated as known")
    nominal = report["effects"]["z"]["nominal"]
    check(
        sum(len(q) == 2 for q in directions.values()) == nominal["complete_contrasts"]
        and sum(q in ([1, 1], [-1, -1]) for q in directions.values()) == len(nominal["confirmed"]),
        "Inflated replication",
    )
    return dict(
        assigned=len(rows),
        parents=2,
        interrupted=[n + 1 for n in gaps],
        complete=len(rows) - len(gaps),
        matched_predictions=len(errors),
        commands=totals["grasp"] + totals["carry"],
        placements=0,
        opportunity_qualified=False,
        autonomous_credit=False,
        verdict="INCOMPLETE",
    )


def validate(full=False):
    prior.validate()
    body = signed(MANIFEST)
    check(body["files"] == files() and body["evidence"] == inspect(), "Inventory changed")
    if full:
        from training.revision_v226_support import (
            before,
            continuation,
            measure,
            motors,
            results,
            inspection,
            input_audit,
            visibility,
            close,
        )

        check(before.reproduce() == before.verified()["errors"], "Old model reproduction")
        continuation.run(again=True)
        measure.run(again=True)
        motors.run(again=True)
        results.run(again=True)
        visibility.run(again=True)
        input_audit.run(again=True)
        check(inspection.render() == inspection.HTML.read_bytes(), "Viewer changed")
        check(close.capacity() == read(at("capacity")), "Capacity changed")
    return dict(body["evidence"], full=full)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true")
    print(json.dumps(validate(ap.parse_args().full), sort_keys=True))
