"""Check the offline evidence without opening task archives. --full repeats the offline work."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/revision-v226-20261216"
PUBLIC = "1a75e3f36bd76ca58916e88c7f2a900e395e8e4a908b7df3029b7b1064663469"
CASES = (
    "provenance role_budget capacity_witness shortcut_replay opportunity readiness control_replay "
    "effect_probe reset stability fixture_probe route_probe planner attribution probes rehearsal "
    "repair_fit discovery_probe"
).split()
PANEL = [[-12, 13], [0, 13], [12, 13], [12, 17], [22, 13], [32, 13], [32, 17]]


def check(test, why):
    if not test:
        raise ValueError(why)


def serial(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.read_bytes()).hexdigest()


def read(p):
    x = json.loads(p.read_bytes())
    check(serial(x) == p.read_bytes(), "Noncanonical evidence " + str(p))
    return x


def manifest():
    seal = read(OUT / "manifest.json")
    x = seal["body"]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC)).verify(
        bytes.fromhex(seal["signature"]), serial(x)
    )
    check(
        x["cases"] == CASES
        and x["role"] == "offline integrity only"
        and x["live_starts"] == 0
        and x["model_promoted"] is False,
        "Wrong release",
    )
    for name, key in x["files"].items():
        p = ROOT / name
        check(
            not p.is_symlink() and p.resolve().is_relative_to(ROOT) and sha(p) == key,
            "Missing or changed file " + name,
        )
    for directory, pattern in ((OUT, "*"), (ROOT / "training/revision_v226", "*.py")):
        actual = {
            str(p.relative_to(ROOT))
            for p in directory.rglob(pattern)
            if p.is_file() and p != OUT / "manifest.json"
        }
        check(
            actual == {k for k in x["files"] if (ROOT / k).is_relative_to(directory)},
            "Evidence inventory changed",
        )
    plan = read(ROOT / "plans/revision-v226-offline.json")
    check(
        plan["live_starts"] == 0
        and not any(
            plan[k]
            for k in (
                "confirmation",
                "promotion",
                "training_on_robot_data",
                "seat_authority",
                "physical_claim",
                "policy_updates",
            )
        ),
        "Changed permission",
    )
    for path, key in plan["digest"].items():
        check(sha(ROOT / path) == key, "Predecessor digest " + path)
    return x


def read_journal(path, model, head):
    records = []
    prior = model
    for i, line in enumerate(path.read_bytes().splitlines()):
        x = json.loads(line)
        check(
            x["seq"] == i
            and x["prev"] == prior
            and serial(x) == line
            and (not records or x["ns"] >= records[-1]["ns"]),
            "Record sequence",
        )
        prior = sha(line)
        records.append(x)
    check(head == prior and len(records) >= 3, "Truncated command")
    return records


def _release(item):
    check(item["forecast"]["endpoint"] == "opening_and_withdrawal", "Invalid endpoint")
    vec = []
    for term in item["forecast"]["members"]:
        p = term["distribution"]
        q = term["conditional_ow"]
        check(
            len(p) == len(q) == 4
            and all(len(pair) == 2 for pair in q)
            and all(0 <= x <= 1 for x in p + [v for pair in q for v in pair])
            and abs(math.fsum(p) - 1) < 1.0e-6
            and abs(term["transport"] - 0.9) < 1.0e-6,
            "Invalid distribution",
        )
        vec.append(
            term["transport"]
            * (math.fsum(w * (a * b) for w, (a, b) in zip(p, q, strict=True)) / math.fsum(p))
        )
    check(len(vec) == 3, "Missing member")
    return sum(vec) / 3


def check_command(records, ref, model, actor, *, nominal, neural):
    kinds = ["decision", "proposal", "applied"]
    if nominal and not neural:
        kinds.append("decision")
    check(
        [r["kind"] for r in records] == kinds
        and [r["tick"] for r in records] == [0, 0, 0, 1][: len(kinds)],
        "Unexpected motion or skipped proposal",
    )
    d, p, a = (r["data"] for r in records[:3])
    if len(records) == 4:
        stop = records[-1]["data"]
        check(
            stop["skill"] == "STOP"
            and stop["selected"] is None
            and stop["observation"] == a["next"],
            "Missing budget stop",
        )
    if nominal:
        check(
            sha(serial(d)) == ref["decision"] and d["observation"] == ref["observation"],
            "Wrong view",
        )
    check(
        d["model"] == model
        and d["actor"] == p["actor"] == actor
        and d["calibration"] is None
        and d["skill"] == "GRASP",
        "Unexpected decoder",
    )
    check(
        d["wire"] == p["wire"] == ref["wire"]
        and p["decision"] == sha(serial(records[0]))
        and a["proposal"] == sha(serial(records[1]))
        and not p["guard"]["veto"],
        "Wrong command",
    )
    check(
        len(bytes.fromhex(p["target"])) == 36
        and p["target"] == a["readback"] == ref["target"]
        and sha(struct.pack("<%df" % len(p["raw"]), *p["raw"])) == ref["raw"],
        "Changed raw or applied command",
    )
    check(
        [[o["intent"]["x"], o["intent"]["z"]] for o in d["options"][:7]] == PANEL
        and d["veto"] == [None] * 7 + ["sensor_entry"] * 2,
        "Unregistered offers",
    )
    for (x, z), g in zip(PANEL, d["goals"][:7], strict=True):
        code = bytes.fromhex(g)
        values = struct.unpack("<6f", code)
        check(
            all(map(math.isfinite, values))
            and code[8:12] == struct.pack("<f", z / 1000)
            and code[16:] == struct.pack("<2f", (x - 10) / 22, (z - 15) / 2),
            "Goal does not encode x and z",
        )
    s = d["scores"][:7]
    ix = s.index(max(s))
    check(
        max(s) > 0 and d["selected"] == ix and d["goal"] == d["goals"][ix] == ref["goal"],
        "Substituted grasp",
    )
    if neural:
        check(
            ix == ref["chosen"] and s == ref["values"] == [_release(y) for y in d["estimates"][:7]],
            "Unexplained reset scores",
        )
    return ix


def check_reports(root):
    data = {key: read(root / (key + ".json")) for key in CASES}
    c, r = data["control_replay"], data["reset"]
    check(
        c["physical_writes"] == 0
        and r["actual_motion"] is r["promoted"] is r["seating"] is False
        and r["exact_backup_replays"] == 32
        and r["panel"] == PANEL,
        "Unsupported motion claim",
    )
    count = 0
    for name, rows, model in (
        ("control_replay", c["receipts"], c["model"]),
        ("reset", r["records"], r["identity"]),
    ):
        heads = read(root / "journals" / (name + ".json"))
        check(
            len(heads) == len(rows) == 32
            and sha(serial(sorted(x["observation"] for x in rows))) == c["cohort"],
            "Missing capture",
        )
        neural = name == "reset"
        winners = Counter()
        for i, (h, row) in enumerate(zip(heads, rows, strict=True)):
            check(set(h) == ({"head"} if neural else {"head", "patch_head"}), "Incomplete patches")
            for key, last in h.items():
                suffix = "" if key == "head" else "-patch"
                log = read_journal(root / "journals" / name / f"{i:02d}{suffix}.jsonl", model, last)
                ix = check_command(
                    log, row, model, c["actor"], nominal=key == "head", neural=neural
                )
                if key == "head":
                    winners[str(ix)] += 1
                count += 1
        if neural:
            check(dict(winners) == r["selected"], "Altered choices")
    check(
        count == 96
        and data["stability"]["reset"] == sha(root / "reset.json")
        and data["fixture_probe"]["analysis"] == sha(root / "stability.json"),
        "Detached analysis",
    )
    ready = data["readiness"]
    check(
        set(ready["families"]) == {"free", "flat2"}
        and not ready["authorization"]
        and not any(a["eligible"] for a in ready["families"].values()),
        "Family bypass",
    )
    q = data["shortcut_replay"]["all"]
    check(
        q["n"] == 32
        and max(q["max_error"].values()) <= 1.0e-6
        and q["possible_flips"] == q["uniform_flips"] == 0,
        "Broken historical control",
    )
    p = data["provenance"]
    check(
        p["assigned"] == 1936 and len(p["signed_chain"]) == 26 and not p["new_fitting_authorized"],
        "Changed roster history",
    )
    fit = data["repair_fit"]
    check(
        set(fit["updates"]) == {"EXTEND", "SCORE", "FORECAST", "DYNAMICS", "FIXTURE"}
        and fit["updates"]["EXTEND"]["hand_export"] is None
        and not fit["seating_authority"]
        and fit["synthetic_only"]
        and not fit["operational_fits"],
        "Training boundary changed",
    )
    e = data["rehearsal"]
    check(
        e["software_only"]
        and e["rq3"] == "NOT RUN"
        and not e["promoted"]
        and e["physical_starts"] == 0
        and len(e["cases"]) == 12
        and len(e["monitor"]) == 10,
        "Lost negative or synthetic cases",
    )
    check(
        {k: v["disposition"] for k, v in e["cases"].items() if v["active"] != v["parent"]}
        == {"actionable": "SCORE", "alternate": "DYNAMICS"},
        "Unexpected mock commit",
    )
    check(
        data["discovery_probe"]["rq1"] == "NOT RUN"
        and not data["discovery_probe"]["c1_ready"]
        and not data["opportunity"]["assigned_physical_starts"]
        and not data["planner"]["selected_actor_executed"]
        and data["role_budget"]["status"] == "BLOCKED",
        "Unsupported promotion",
    )
    return dict(
        cases=len(data),
        journals=count,
        views=r["n"],
        live_starts=0,
        promotion=False,
        real_RQ3="NOT RUN",
        phase_E="SEALED",
    )


def validate(full=False):
    manifest()
    verdict = check_reports(OUT)
    if full:
        sys.path.insert(0, str(ROOT))
        from training.revision_v226 import run, viewer

        check(
            list(run.CASES) == CASES
            and run.verify_journals(OUT) == 96
            and viewer.render(OUT) == (OUT / "replay.html").read_bytes(),
            "Broken full inventory",
        )
        run.reproduce(OUT)
    return dict(verdict, full_reproduction=full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    print(json.dumps(validate(parser.parse_args().full), sort_keys=True))
