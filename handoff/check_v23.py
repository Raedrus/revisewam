"""Verify C0 occupied-carrier interventions and reconstruct the comparisons. No simulator access."""

from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from statistics import mean
import math, json, sys, argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226_redesign as prior, check_v226_contrast as parent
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
from training.revision_v23 import contrast

REPORT = ROOT / "reports/revision-v23-20261216"
PLAN = ROOT / "plans/revision-v23-carrier.json"
DIR = ROOT / "training/revision_v23"
MANIFEST = REPORT / "manifest.json"


def at(name):
    return REPORT / (name + ".json")


def files():
    paths = [
        Path(__file__).resolve(),
        PLAN,
        parent.MANIFEST,
        ROOT / "REVISEWAM_2_3_CARRIER_DESIGN.md",
        *(ROOT / "sim/revisewam_v23").rglob("*.py"),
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
    book = read(at("v23-carrier-allocation"))
    scope = signed(at("readout"))
    check(
        cfg["previous"] == sha(parent.MANIFEST)
        and not any(cfg["forbidden"].values())
        and cfg["history"] == book["parent"] == parent.signed(parent.at("lineage"))["head"]
        and cfg["stations"] == {"west": -12, "east": 12} == scope["tracks"]
        and cfg["feeds"] == {"open": None, "g16": 16, "g4": 4}
        and scope["conditions"] == ["open", "g16", "g4"]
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
        and len(rows) == len({r["slot"] for r in rows}) == 168
        and {contrast.cellkey(r) for r in rows}
        == set(
            product(range(2), ("west", "east"), ("open", "g16", "g4"), map(tuple, PANEL), range(2))
        ),
        "Wrong panel",
    )
    slots = []
    groups = {}
    for i, r in enumerate(rows):
        check(
            r["batch"] == i // 42
            and r["layout"] == ["west", "east", "east", "west"][r["batch"]]
            and r["ordinal"] == i // 84
            and r["gap"] == {"open": None, "g16": 16, "g4": 4}[r["mode"]]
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
    raw = evidence(at("v23-carrier-sources"))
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
            and rgb["authority"] == sha(at("v23-carrier-allocation"))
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
        and ledger["source"] == sha(at("v23-carrier-sources"))
        and ledger["authority"] == raw["allocation"] == sha(at("v23-carrier-allocation"))
        and ledger["slots"] == 168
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
    prior.recover(
        trial["primary"]["total"], list(residuals.values()), [rows[i]["ordinal"] for i in residuals]
    )
    rankings = d["rankings"]["records"]
    available = [i for i, t in enumerate(rankings) if t["usable"]]
    matched = {}
    for first, second in (("open", "g16"), ("open", "g4"), ("g16", "g4")):
        key = first + "_" + second
        task = trial["changes"][key]
        comparisons = []
        pairs = []
        errors = []
        for i, r in enumerate(rows):
            if r["mode"] != first:
                continue
            j = ids[r["ordinal"], r["layout"], second, tuple(r["goal"]), r["repeat"]]
            if i in available and j in available:
                comparisons.append([i, j])
            if i not in residuals or j not in residuals or not allow[r["ordinal"], r["layout"]]:
                continue
            pairs.append([i, j])
            errors.append(
                [
                    [[v - u for u, v in zip(x, y, strict=True)] for x, y in zip(a, b, strict=True)]
                    for a, b in zip(residuals[i], residuals[j], strict=True)
                ]
            )
        check(
            pairs == task["matched_ids"] and comparisons == task["pairs_with_ranking"],
            "Altered contrast coverage",
        )
        matched[key] = len(pairs)
        prior.recover(task["change"]["total"], errors, [rows[i]["ordinal"] for i, j in pairs])
        for m, name in enumerate(NAMES):

            def arg(i, j=m):
                return rankings[i]["choices"][1][j]

            counts = trial["choices"][name]
            check(
                counts["n"] == len(available)
                and counts["vs_C"] == sum(arg(i) != arg(i, 0) for i in available)
                and counts["vs_mean"] == sum(arg(i) != arg(i, 13) for i in available)
                and counts["changes"][key] == sum(arg(i) != arg(j) for i, j in comparisons),
                "Wrong rank changes",
            )
    return len(residuals), matched


def opportunity(rows, observations, labels, panel):
    """Recompute the table ceilings and both-direction wins without the study reducer."""
    alignment = {(m["parent"], m["rack"]): m["eligible"] for m in panel["alignment"]}
    flags = {}
    for r, o, y in zip(rows, observations, labels, strict=True):
        k = (r["ordinal"], r["layout"], r["mode"])
        g = tuple(r["goal"])
        flags.setdefault(k, {}).setdefault(g, []).append(
            y if o["exact"] and alignment[k[:2]] else None
        )
    for group in ("full", "historical"):
        rec = panel[group]
        actions = list(map(tuple, rec["actions"]))

        def win(k, g):
            return flags[k][g] == [True, True]

        best = sum(any(win(k, g) for g in actions) for k in flags)
        check(best == rec["hindsight"] and len(flags) == rec["n"] == 12, "Different hindsight")
        for key, field in (
            ("constant", lambda k: 0),
            ("rack", lambda k: k[1]),
            ("preparation", lambda k: k[2]),
            ("presence", lambda k: (k[1], k[2] != "open")),
            ("both", lambda k: k[1:]),
        ):
            splits = defaultdict(list)
            for k in flags:
                splits[field(k)].append(k)
            known = sum(
                max(sum(win(k, g) for k in subset) for g in actions) for subset in splits.values()
            )
            possible = sum(
                max(sum(False not in flags[k][g] for k in subset) for g in actions)
                for subset in splits.values()
            )
            row = rec["tables"][key]
            check(
                (row["known"], row["potential"], row["gap"])
                == (known, possible, (best - possible) / 12),
                "Table drift",
            )
        for item in rec["contrasts"].values():
            a, b = item["feeds"]
            expected = set()
            for l, x, y in product(("west", "east"), actions, actions):
                if x == y:
                    continue
                if all(
                    win((p, l, a), x)
                    and win((p, l, b), y)
                    and flags[p, l, b][x] == [False, False]
                    and flags[p, l, a][y] == [False, False]
                    for p in range(2)
                ):
                    expected.add((l, x, y))
            got = {(t["rack"], tuple(t["first"]), tuple(t["second"])) for t in item["reversals"]}
            check(
                got == expected
                and len(item["directions"]) == 2 * len(actions) * (len(actions) - 1),
                "Reversal drift",
            )


def endpoint(t):
    """Recompute clear withdrawal from primitive sensor events without the model stack."""
    if t["status"] in ("interrupted", "sensor_fault", "missing"):
        return None
    opening = t["events"]["O"]["value"]
    withdrawal = t["events"]["W"]["value"]
    check(opening is t["opening"] and withdrawal is t["withdrawal"], "Sensor substitution")
    if t["status"] != "withdrawn" or opening is False or withdrawal is False:
        return False
    return True if opening is True and withdrawal is True else None


def check_scores(rows, obs, audit):
    """No physical state is loaded. Check all denominators and reviewer disagreements."""

    def group(indices, census):
        ids = list(indices)
        q = audit["records"]
        check(
            census["assigned"] == len(ids)
            and census["seats"] == sum(q[i]["success"] is True for i in ids)
            and census["unknown"] == sum(q[i]["success"] is None for i in ids)
            and census["withdrawn"] == sum(q[i]["scored"] for i in ids)
            and census["reasons"] == Counter(q[i]["reason"] for i in ids),
            "Changed audit denominator",
        )
        for field, rgb, target in (
            ("raw_false_seats", "s", False),
            ("raw_missed_seats", "m", True),
            ("uncalled_seats", "u", True),
        ):
            check(
                census[field]
                == [i for i in ids if obs[i]["rgb"] == rgb and q[i]["success"] is target],
                "Changed review calls",
            )
        check(
            census["clear_without_seat"]
            == [i for i in ids if obs[i]["clear"] is True and q[i]["success"] is False]
            and census["seat_without_clear"]
            == [i for i in ids if obs[i]["clear"] is not True and q[i]["success"] is True],
            "Changed endpoint discrepancy",
        )

    group(range(len(rows)), audit["total"])
    check(set(audit["by"]) == {"layout", "goal", "mode", "ordinal"}, "Missing groups")
    for field, groups in audit["by"].items():
        check(set(groups) == {str(r[field]) for r in rows}, "Omitted audit rows")
        for key, census in groups.items():
            group([i for i, r in enumerate(rows) if str(r[field]) == key], census)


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
        check(t["clear"] is endpoint(t), "Changed release endpoint")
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
    check_scores(rows, obs, checks)
    truth = [r["success"] for r in checks["records"]]
    for name, menu in (("full", "panel_mm"), ("historical", "historical_mm")):
        check(
            contrast.menus(rows, obs, truth, results["release"]["alignment"], cfg[menu])
            == checks[name],
            "Different external audit",
        )
    check(
        sum(t is True for t in truth) == checks["total"]["seats"]
        and checks["total"]["assigned"] == 168
        and [i for i, t in enumerate(obs) if t["clear"] is True and truth[i] is False]
        == checks["total"]["clear_without_seat"],
        "External summary",
    )
    opportunity(rows, obs, [o["clear"] for o in obs], results["release"])
    opportunity(rows, obs, truth, dict(checks, alignment=results["release"]["alignment"]))
    n, p = predictions(rows, d)
    return dict(
        assigned=168,
        parents=2,
        observed=n,
        paired=p,
        interruptions=d["lineage"]["interrupted"],
        calls=motor["counts"]["calls"],
        actuator_writes=motor["counts"]["written"],
        released=results["release"]["total"]["clear"],
        audit_seats=checks["total"]["seats"],
        sensor_reversals={
            k: len(a["reversals"]) for k, a in results["release"]["full"]["contrasts"].items()
        },
        external_reversals={k: len(a["reversals"]) for k, a in checks["full"]["contrasts"].items()},
        qualification=False,
        autonomous=False,
        repair=False,
    )


def check_handoff_faults(rows):
    data = signed(at("handoff-audit"))
    obs = signed(at("observations"))["records"]
    check(
        data["source"] == sha(at("observations")) and data["decision"] == sha(at("sensor-results")),
        "Detached post hoc diagnosis",
    )
    count = Counter()
    for t, h in zip(obs, data["records"], strict=True):
        check(t["slot"] == h["slot"] and t["status"] == h["status"], "Changed attempt")
        count[h["fit"]] += 1
        if t["hand"] is None:
            check(h["fit"] == "not_attempted", "Handoff without a call")
            continue
        check(
            h["gate"] is t["hand"]["gate"]
            and (h["fit"] == "fit") == (h["gate"] is not None)
            and h["arrival_gap_mm"] == t["hand"]["gap"]
            and h["optical"] == (t["hand"]["optical"] is not None)
            and (h["gate"] is None) == (h["status"] == "sensor_fault"),
            "Changed diagnosis",
        )
        if "inferred_vertical_mm" in h["details"]:
            dz = h["details"]["inferred_vertical_mm"]
            check(
                h["fit"]
                == ("above_fit_range" if dz > 10 else "below_fit_range" if dz < -20 else "fit"),
                "Range reclassification",
            )
    check(
        count == data["all"]["fit"]
        and sum(count.values()) == len(rows)
        and data["all"]["faults"] == sum(t["status"] == "sensor_fault" for t in obs),
        "Incomplete handoff audit",
    )


def check_optics():
    result = signed(at("handoff-audit"))
    pose = signed(at("optical-alignment"))
    pitch = signed(at("pitch-check"))
    rows = read(at("assignments"))["rows"]
    check(
        pose["handoff"] == sha(at("handoff-audit"))
        and pitch["source"] == sha(at("optical-alignment"))
        and pose["algorithm"] == sha(ROOT / "training/revision_v21/handoff.py"),
        "Different diagnostics",
    )
    stages = defaultdict(list)
    for x, v, p, r in zip(result["records"], pose["records"], pitch["cases"], rows, strict=True):
        check(v["slot"] == p["slot"] == x["slot"] == r["slot"], "Optical order")
        group = (
            "unresolved"
            if x["status"] == "sensor_fault"
            else (
                "accepted" if x.get("gate") is True else "rejected" if "gate" in x else "no_arrival"
            )
        )
        check(v["group"] == group and p["accepted"] == (group == "accepted"), "Altered admission")
        check(bool(v["estimate"]) == bool(x.get("optical")), "Altered coverage")
        if p["measurement"] is not None:
            check(
                v["estimate"] is not None
                and p["measurement"]["actual_span"] == x["details"]["inferred_vertical_mm"],
                "Wrong span",
            )
        stages[group].append((v["estimate"], p["measurement"], r["mode"]))
    for group, records in stages.items():
        for key, summary in pose["by"][group].items():
            items = [v for v, _, mode in records if key == "all" or key == mode]
            check(
                summary["n"] == len(items)
                and summary["resolved"] == sum(bool(v) for v in items)
                and summary["sensitive"] == Counter(v["sensitive"] for v in items if v),
                "Alignment statistics",
            )
        if group not in ("accepted", "unresolved"):
            continue
        a = [p for _, p, _ in records if p is not None]
        table = pitch[group]
        check(
            len(a) == table["n"] and len(records) == table["assigned"],
            "Changed projection coverage",
        )
        for name in ("measured_pitch", "flat", "opposite"):
            check(
                table[name]["below"] == sum(t[name] < -20 for t in a)
                and table[name]["above"] == sum(t[name] > 10 for t in a)
                and math.isclose(
                    mean(abs(t[name] - t["actual_span"]) for t in a),
                    table[name]["mae_mm"],
                    abs_tol=1e-10,
                ),
                "Projection statistics",
            )


def camera_roster(rows):
    meta = read(at("camera-index"))
    obs = signed(at("observations"))["records"]
    check(
        meta["goal"] == [0, 13]
        and meta["repeat"] == 0
        and meta["observations"] == sha(at("observations"))
        and meta["after"] == sha(at("external-scores")),
        "Wrong reference source",
    )
    grid = list(product(range(2), ("west", "east"), ("open", "g16", "g4")))
    for v, key in zip(meta["rows"], grid, strict=True):
        i = v["index"]
        check(
            contrast.cellkey(rows[i]) == (*key, (0, 13), 0)
            and (v["parent"], v["rack"], v["mode"]) == key,
            "Different reference attempt",
        )
        if obs[i]["status"] == "interrupted":
            check(not v["photos"], "Unknown camera frame")
            continue
        path = f"camera/{i+1:03}/"
        check(
            v["seal"] == path + "seal.json" and sha(REPORT / v["seal"]) == obs[i]["source"],
            "Different image seal",
        )
        packet = read(REPORT / v["seal"])
        expected = {
            name: path + name
            for name in ("start-workspace.png", "arrival-wrist.png", "settled-workspace.png")
            if name in packet
        }
        check(
            v["photos"] == expected
            and "start-workspace.png" in expected
            and all(sha(REPORT / file) == packet[name] for name, file in expected.items()),
            "Changed image bytes",
        )


def validate(full=False):
    parent.validate()
    manifest = signed(MANIFEST)
    check(manifest["files"] == files() and manifest["evidence"] == inspect(), "Package changed")
    timeline = read(at("replay-index"))
    check(
        timeline["sha"] == sha(REPORT / "paired-replay.mp4")
        and timeline["grades"] == sha(at("external-scores"))
        and timeline["observations"] == sha(at("observations"))
        and timeline["fps"] == 30
        and timeline["speed"] == 3
        and sorted(i for g in timeline["segments"] for i in g["indices"]) == list(range(168)),
        "Unverified replay",
    )
    rows = read(at("assignments"))["rows"]
    camera_roster(rows)
    check_handoff_faults(rows)
    check_optics()
    cursor = 0
    for g in timeline["segments"]:
        check(
            g["start"] == cursor
            and [contrast.cellkey(rows[i]) for i in g["indices"]]
            == [
                (g["parent"], g["rack"], m, tuple(g["goal"]), j)
                for j in range(2)
                for m in ("open", "g16", "g4")
            ],
            "Wrong replay segment",
        )
        cursor += g["frames"]
    check(cursor == timeline["total_frames"], "Wrong duration")
    proof = signed(at("checks"))
    check(
        proof["suite"] == sha(REPORT / "regression.txt")
        and (REPORT / "regression.txt")
        .read_text()
        .splitlines()[-1]
        .startswith(str(proof["passed"]) + " passed")
        and proof["viewer"]["frames"] == timeline["total_frames"]
        and proof["viewer"]["chapters"] == len(timeline["segments"]) == 28
        and proof["viewer"]["attempt_marks_checked"] == 2 * len(rows)
        and set(proof["replays"]) == {"starts", "predict", "rank", "observe", "analysis"}
        and proof["full_command_replay"]
        and not proof["simulated_again"],
        "Broken verification record",
    )
    budget = signed(at("planning"))
    check(
        budget["source"] == sha(at("lineage"))
        and not budget["enrolled"]
        and not budget["qualification"]
        and budget["publication_probability"] is None,
        "Unsealed capacity",
    )
    if full:
        from training.revision_v23 import (
            run,
            budget as plan,
            handoff_audit,
            optics,
            pitch_check,
            inspection,
        )

        check(plan.build() == budget, "Planning drift")
        check(
            optics.build() == signed(at("optical-alignment"))
            and pitch_check.build() == signed(at("pitch-check")),
            "Optical drift",
        )
        check(inspection.page() == (REPORT / "inspect.html").read_bytes(), "Viewer mismatch")
        check(handoff_audit.build() == signed(at("handoff-audit")), "Changed sensor fault trace")

        for stage in ("starts", "predict", "rank", "observe", "motors", "verify"):
            run.run(stage, True)
    return dict(manifest["evidence"], full=full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    print(json.dumps(validate(p.parse_args().full), sort_keys=True))
