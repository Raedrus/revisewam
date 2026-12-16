"""Verify I-10 frozen interventions and reconstruct the comparisons. No simulator access."""

from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from statistics import mean
import math, json, sys, argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226_redesign as prior
from handoff.check_v226_redesign import (
    sha,
    read,
    signed,
    serial,
    check,
    chain,
    evidence,
    stamp,
    PANEL,
    NAMES,
    DIETS,
)
from training.revision_v226_contrast import contrast

REPORT = ROOT / "reports/revision-v226-contrast-20261216"
PLAN = ROOT / "plans/revision-v226-contrast.json"
DIR = ROOT / "training/revision_v226_contrast"
MANIFEST = REPORT / "manifest.json"


def at(name):
    return REPORT / (name + ".json")


def files():
    paths = [
        Path(__file__).resolve(),
        PLAN,
        prior.MANIFEST,
        *DIR.rglob("*.py"),
        *(p for p in REPORT.rglob("*") if p.is_file() and p != MANIFEST),
    ]
    check(
        all(p.resolve().is_relative_to(ROOT) and not p.is_symlink() for p in paths),
        "Untrusted file",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def design():
    cfg = json.loads(PLAN.read_bytes())
    data = read(at("assignments"))
    book = read(at("v226-contrast-allocation"))
    scope = signed(at("readout"))
    check(
        cfg["previous"] == sha(prior.MANIFEST)
        and not any(cfg["forbidden"].values())
        and cfg["history"] == book["parent"] == prior.signed(prior.at("lineage"))["head"]
        and cfg["panel_mm"] == PANEL
        and cfg["bundle"] == scope["actors"]
        and tuple(scope["names"]) == NAMES
        and tuple(scope["diets"]) == DIETS
        and not (scope["eligible"] or scope["qualification"] or scope["training"])
        and book["plan"] == sha(PLAN)
        and book["bundle"] == sha(at("assignments"))
        and book["cycle"] == cfg["id"]
        and book["created"] < stamp(scope),
        "Prior changed",
    )
    for d in (scope["files"], data["bindings"]):
        prior.check_sources(
            {k: v for k, v in d.items() if not k.startswith("outputs/") or (ROOT / k).exists()}
        )
    rows = data["rows"]
    check(
        book["rows"] == sha(serial(rows))
        and book["scope"] == sha(serial([book["plan"], book["rows"]]))
        and len(rows) == len({r["slot"] for r in rows}) == 112
        and {contrast.cellkey(r) for r in rows}
        == set(product(range(2), ("IO", "OI"), ("free", "flat2"), map(tuple, PANEL), range(2))),
        "Wrong panel",
    )
    slots = []
    groups = {}
    for i, r in enumerate(rows):
        check(
            r["batch"] == i // 28
            and r["layout"] == ["IO", "OI", "OI", "IO"][r["batch"]]
            and r["ordinal"] == i // 56
            and r["gap"] is None
            and r["arm"] == "P1"
            and r["role"] == "intervention_test"
            and groups.setdefault(r["ordinal"], (r["group"], r["jitter"]))
            == (r["group"], r["jitter"]),
            "Changed family",
        )
        slots.append(
            dict(
                slot=r["slot"],
                parent=r["group"],
                role=r["role"],
                lane="route",
                cycle=cfg["id"],
                bundle=book["bundle"],
                preparation=sha(serial(r["jitter"])),
            )
        )
    check(
        len({r["parent"] for r in slots}) == len({r["preparation"] for r in slots}) == 2
        and slots == book["allocations"]
        and chain(
            "allocation", book["scope"], book["parent"], book["created"], slots, book["signature"]
        )
        == book["root"],
        "Allocation seal",
    )
    for k in ("free", "balanced"):
        path = f"outputs/revision-v226-redesign-20261216/{k}.weights"
        check(
            scope["files"][path] == signed(prior.at("trained"))["models"][k]["sha"],
            "Predictor changed",
        )
    return cfg, rows, book


def chronology(rows, book):
    raw = evidence(at("v226-contrast-sources"))
    ledger = signed(at("lineage"))
    h = book["root"]
    last = issued = book["created"]
    broken = []
    for i, (r, t) in enumerate(zip(rows, raw["records"], strict=True)):
        src = t["source"]
        check(
            src["slot"] == r["slot"]
            and last < src["begun"] < src["finished"] < stamp(t)
            and issued < stamp(t)
            and src["finished"] < book["created"] + 14400 * 10**9,
            "Out-of-order recording",
        )
        h = chain("source", book["scope"], h, stamp(t), [src], t["signature"])
        issued = stamp(t)
        last = src["finished"]
        if src["state"] == "interrupted":
            path = at(f"interruptions/{i:03}")
            check(not signed(path)["retry"] and sha(path) == src["payload"], "Replaced attempt")
            broken.append(i)
            continue
        note = at("blind/" + r["slot"])
        seal = at("receipts/" + r["slot"])
        rgb = signed(note)
        done = signed(seal)
        check(
            src["state"] == "complete"
            and src["begun"] < stamp(rgb) < stamp(done) == src["finished"]
            and rgb["slot"] == done["slot"] == r["slot"]
            and rgb["authority"] == sha(at("v226-contrast-allocation"))
            and rgb["seal"] == src["payload"]
            and done["blind"] == sha(note)
            and ledger["receipts"][r["slot"]] == sha(seal),
            "Post-score or substituted optical answer",
        )
    if raw["pairs"]:
        m = serial(
            dict(
                schema="rw22-v1",
                kind="distinct",
                plan=book["scope"],
                parent=h,
                issued=stamp(raw["distinct"]),
                pairs=raw["pairs"],
            )
        )
        sig = bytes.fromhex(raw["distinct"]["signature"])
        prior.prior.KEY.verify(sig, m)
        h = sha(m + sig)
    check(
        h == ledger["head"] == raw["head"]
        and ledger["source"] == sha(at("v226-contrast-sources"))
        and ledger["authority"] == raw["allocation"] == sha(at("v226-contrast-allocation"))
        and ledger["slots"] == 112
        and ledger["interrupted"] == broken
        and ledger["retired"] == 2,
        "Wrong ledger",
    )
    seq = [
        "readout",
        "lineage",
        "starts",
        "forecasts",
        "rankings",
        "observations",
        "motors",
        "sensor-results",
        "external-scores",
    ]
    d = {k: signed(at(k)) for k in seq}
    check(
        issued < stamp(ledger) and all(stamp(d[l]) < stamp(d[r]) for l, r in zip(seq, seq[1:])),
        "Broken barrier",
    )
    for name, field, target in (
        ("starts", "scope", "readout"),
        ("starts", "lineage", "lineage"),
        ("forecasts", "starts", "starts"),
        ("rankings", "forecasts", "forecasts"),
        ("observations", "rank", "rankings"),
        ("observations", "source", "lineage"),
        ("motors", "observations", "observations"),
        ("sensor-results", "motions", "motors"),
        ("sensor-results", "scope", "readout"),
        ("sensor-results", "observations", "observations"),
        ("sensor-results", "forecasts", "forecasts"),
        ("external-scores", "results", "sensor-results"),
    ):
        check(d[name][field] == sha(at(target)), "Detached " + name)
    for k in seq[2:]:
        if k == "sensor-results":
            continue
        check(
            [q["slot"] for q in d[k]["entries" if k == "motors" else "records"]]
            == [r["slot"] for r in rows],
            "Wrong attempt order",
        )
    return d, raw


def predictions(rows, d):
    record = d["forecasts"]
    raw = (REPORT / "grips.f64").read_bytes()
    check(
        record["sha"] == sha(raw)
        and record["parent"] == sha(prior.at("trained"))
        and tuple(record["arms"]) == NAMES
        and tuple(record["training"]) == DIETS
        and not (d["rankings"]["execution"] or d["rankings"]["seat"]),
        "Changed forecasts",
    )
    size = 8 * 2 * 7 * 4 * 3 * 18 * 4
    pos = 0
    residuals = {}
    command = None
    for i, (r, f, pre, rank, o) in enumerate(
        zip(
            rows,
            record["records"],
            d["starts"]["records"],
            d["rankings"]["records"],
            d["observations"]["records"],
            strict=True,
        )
    ):
        check(
            f["usable"] == pre["usable"] == rank["usable"] and pre["source"] == o["source"],
            "Missing preimage",
        )
        if not f["usable"]:
            check(not o["exact"] and not o["available"], "Unsupported claim")
            continue
        packet = raw[pos * size : (pos + 1) * size]
        check(
            len(packet) == size
            and f["packet"] == sha(packet)
            and f["position"] == pos
            and len(set(f["goals"])) == 7,
            "Wrong branch",
        )
        pos += 1
        a = memoryview(packet).cast("d")
        check(all(math.isfinite(z) for z in a), "Unbounded grip")
        prior_only = [
            a[v * 72 + b * 4 + c]
            for v in range(2 * 7 * 4 * 3)
            for b in (0, 13, 14)
            for c in range(4)
        ]
        check(command is None or prior_only == command, "Command prior received scene")
        command = prior_only
        for scores, choice in zip(rank["scores"], rank["choices"], strict=True):
            check(len(scores) == 7 and len(choice) == 18, "Changed menu length")
            for p, x in zip(zip(*scores, strict=True), choice, strict=True):
                check(all(0 <= u <= 1 for u in p) and x == p.index(max(p)), "Wrong shadow winner")
        j = PANEL.index(r["goal"])
        check(f["goals"][j] == o["goal"] and o["exact"], "Different projected and executed goal")
        if not o["available"]:
            continue
        held = o["hand"]["codes"]
        residuals[i] = [
            [
                [
                    mean(a[((((k * 7 + j) * 4 + y) * 3 + s) * 18 + m) * 4 + c] for s in range(3))
                    - held[y][c]
                    for y in range(4)
                    for c in range(4)
                ]
                for m in range(18)
            ]
            for k in range(2)
        ]
    check(
        pos * size == len(raw) and record["shape"] == [pos, 2, 7, 4, 3, 18, 4], "Surplus forecasts"
    )
    result = d["sensor-results"]
    trial = result["diagnostic"]
    check(
        list(residuals) == trial["factual_ids"] and trial["names"] == list(NAMES),
        "Different grip coverage",
    )
    ids = {contrast.cellkey(r): i for i, r in enumerate(rows)}
    allow = {(p["parent"], p["rack"]): p["eligible"] for p in result["release"]["alignment"]}
    comparisons = []
    paired = []
    errors = []
    rankings = d["rankings"]["records"]
    for i, r in enumerate(rows):
        if r["mode"] != "free":
            continue
        other = (r["ordinal"], r["layout"], "flat2", tuple(r["goal"]), r["repeat"])
        j = ids[other]
        if rankings[i]["usable"] and rankings[j]["usable"]:
            comparisons.append([i, j])
        if i not in residuals or j not in residuals or not allow[other[:2]]:
            continue
        paired.append([i, j])
        errors.append(
            [
                [
                    [v - u for u, v in zip(vec, vec2, strict=True)]
                    for vec, vec2 in zip(a, b, strict=True)
                ]
                for a, b in zip(residuals[i], residuals[j], strict=True)
            ]
        )
    check(
        paired == trial["matched_ids"] and comparisons == trial["pairs_with_ranking"],
        "Unmatched comparison",
    )
    prior.recover(
        trial["primary"]["total"], list(residuals.values()), [rows[i]["ordinal"] for i in residuals]
    )
    prior.recover(trial["change"]["total"], errors, [rows[i]["ordinal"] for i, _ in paired])
    for m, key in enumerate(NAMES):
        valid = [i for i, k in enumerate(rankings) if k["usable"]]

        def arg(i, j=m):
            return rankings[i]["choices"][1][j]

        rec = trial["choices"][key]
        check(
            rec["n"] == len(valid)
            and rec["vs_C"] == sum(arg(i) != arg(i, 0) for i in valid)
            and rec["vs_mean"] == sum(arg(i) != arg(i, 13) for i in valid)
            and rec["compared"] == len(comparisons)
            and rec["across_pairs"] == sum(arg(i) != arg(j) for i, j in comparisons),
            "Wrong decisions",
        )
    return len(residuals), len(paired)


def inspect():
    cfg, rows, book = design()
    d, raw = chronology(rows, book)
    motor = d["motors"]
    results = d["sensor-results"]
    checks = d["external-scores"]
    obs = d["observations"]["records"]
    check(
        not results["authorized"]
        and results["disposition"] == "KEEP"
        and not d["observations"]["qualified"]
        and not d["observations"]["seat_signal"],
        "Promotion path",
    )
    for t, r, z, m in zip(obs, raw["records"], checks["records"], motor["entries"], strict=True):
        check(
            t["source"] == r["source"]["payload"] and t["status"] == m["status"],
            "Different sensor exposure",
        )
        if t["status"] == "interrupted":
            check(
                z["success"] is None and not t["available"] and not m["calls"],
                "Interrupted trial credited",
            )
            continue
        k = t["slot"]
        final = signed(at("receipts/" + k))
        blind = signed(at("blind/" + k))
        check(
            t["rgb"] == blind["answer"]
            and t["blind"] == final["blind"]
            and m["seal"] == t["source"]
            and m["calls"] == m["grasp"] + m["carry"] + m["place"] + m["vetoes"]
            and m["written"] == m["calls"] - m["vetoes"] + m["hold"] == len(final["ticks"]),
            "Drive audit",
        )
        check(
            z["scored"] == (m["status"] == "withdrawn")
            and m["hold"] == (45 if z["scored"] else 0)
            and t["events"]["S"]["value"] is None
            and t["events"]["Y"]["value"] is not True,
            "Settlement or seating proxy",
        )
        if z["scored"]:
            check(
                z["source"] == final["sink"] and z["success"] == all(z["checks"].values()),
                "Different physical verdict",
            )
        else:
            check(final["sink"] is None and not z["success"], "Terminal credit without settlement")
    check(
        motor["counts"] == {j: sum(x[j] for x in motor["entries"]) for j in motor["counts"]},
        "Changed totals",
    )
    check(results["release"] == contrast.report(rows, obs, cfg), "Incorrect sensor contrast")
    truth = [r["success"] for r in checks["records"]]
    for name, menu in (("full", "panel_mm"), ("historical", "historical_mm")):
        check(
            contrast.menus(rows, obs, truth, results["release"]["alignment"], cfg[menu])
            == checks[name],
            "Different external audit",
        )
    check(
        sum(t is True for t in truth) == checks["total"]["seats"]
        and checks["total"]["assigned"] == 112
        and [i for i, t in enumerate(obs) if t["clear"] is True and truth[i] is False]
        == checks["total"]["clear_without_seat"],
        "External summary",
    )
    n, p = predictions(rows, d)
    return dict(
        assigned=112,
        parents=2,
        observed=n,
        paired=p,
        interruptions=d["lineage"]["interrupted"],
        calls=motor["counts"]["calls"],
        actuator_writes=motor["counts"]["written"],
        released=results["release"]["total"]["clear"],
        audit_seats=checks["total"]["seats"],
        sensor_reversals=len(results["release"]["full"]["reversals"]),
        external_reversals=len(checks["full"]["reversals"]),
        qualification=False,
        autonomous=False,
        repair=False,
    )


def validate(full=False):
    prior.validate()
    manifest = signed(MANIFEST)
    check(manifest["files"] == files() and manifest["evidence"] == inspect(), "Package changed")
    timeline = read(at("replay-index"))
    check(
        timeline["sha"] == sha(REPORT / "paired-replay.mp4")
        and timeline["grades"] == sha(at("external-scores"))
        and timeline["observations"] == sha(at("observations"))
        and timeline["fps"] == 30
        and timeline["speed"] == 3
        and sorted(i for g in timeline["segments"] for i in g["indices"]) == list(range(112)),
        "Unverified replay",
    )
    rows = read(at("assignments"))["rows"]
    cursor = 0
    for g in timeline["segments"]:
        check(
            g["start"] == cursor
            and [contrast.cellkey(rows[i]) for i in g["indices"]]
            == [
                (g["parent"], g["rack"], m, tuple(g["goal"]), j)
                for j in range(2)
                for m in ("free", "flat2")
            ],
            "Wrong replay segment",
        )
        cursor += g["frames"]
    check(cursor == timeline["total_frames"], "Wrong duration")
    if full:
        from training.revision_v226_contrast import run

        for stage in ("starts", "predict", "rank", "observe", "motors", "verify"):
            run.run(stage, True)
    return dict(manifest["evidence"], full=full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    print(json.dumps(validate(p.parse_args().full), sort_keys=True))
