"""Offline I-01 integrity. A full replay needs local training-role sensors and weights."""

from collections import Counter
import argparse
import itertools
import json
from pathlib import Path
import sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226 as parent
from handoff.check_v226 import sha, check, read, serial

PUBLIC = "1848d89f4244c3c0b24c4d9f4cbb2dafc5aa7bf593f83e42f9d3ab4ddeee32d4"
OUT = ROOT / "reports/revision-v226-integration-20261216"
SRC = ROOT / "training/revision_v226_integration"
PLAN = ROOT / "plans/revision-v226-integration-offline.json"
ADD = ROOT / "plans/revision-v226-integration-audit.json"
CASES = ("station", "diagnosis", "learning", "revision", "reset", "stream")


def verify_seal():
    x = read(OUT / "manifest.json")
    body = x["body"]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC)).verify(
        bytes.fromhex(x["signature"]), serial(body)
    )
    check(
        body["cases"] == list(CASES) and body["scope"] == "offline integrity only",
        "Changed evidence claim",
    )
    for name, checksum in body["files"].items():
        f = ROOT / name
        check(
            f.resolve().is_relative_to(ROOT) and not f.is_symlink() and sha(f) == checksum,
            "Missing or changed artifact " + name,
        )
    for folder, pattern in ((OUT, "*"), (SRC, "*.py")):
        actual = {
            str(p.relative_to(ROOT))
            for p in folder.rglob(pattern)
            if p.is_file() and p != OUT / "manifest.json"
        }
        check(
            actual == {n for n in body["files"] if (ROOT / n).is_relative_to(folder)},
            "Unexpected inventory",
        )
    cfg = read(PLAN)
    check(
        not any(cfg["authority"].values()) and read(ADD)["predecessor"] == sha(PLAN),
        "Changed permission",
    )
    for name, checksum in cfg["inputs"].items():
        check(sha(ROOT / name) == checksum, "Detached predecessor " + name)
    parent.validate()


def inspect(base):
    doc = {k: read(base / (k + ".json")) for k in CASES}
    s, d = doc["station"], doc["diagnosis"]
    check(
        len(s["rows"]) == s["assigned"] == d["rows"] == 56
        and s["parents"] == 4
        and not s["model_selection"]
        and not s["seating"]
        and d["max_original_error"] <= 1.0e-6,
        "Unreproduced fixture",
    )
    check(
        set(d["scores"]) == {"original", "both", "pool_only", "keys_only"}
        and set(s["comparisons"]) == {"content", "locked", "refreshed", "legacy"},
        "Missing controls",
    )
    for k in s["comparisons"]:
        values = []
        for r in s["rows"]:
            pairs = r["factors"][k]
            check(
                len(pairs) == 3 and all(len(p) == 2 and len(p[0]) == len(p[1]) == 4 for p in pairs),
                "Missing seed or hold",
            )
            for before, after in pairs:
                for a, b in zip(before, after, strict=True):
                    check(
                        len(a) == len(b) == 2 and all(0 <= v <= 1 for v in a + b),
                        "Unobserved event supplied",
                    )
                    values.append(abs(a[0] * a[1] - b[0] * b[1]))
        check(
            abs(sum(values) / len(values) - s["comparisons"][k]["mean_abs"]) < 1.0e-12,
            "Fixture metric changed",
        )
    check(
        s["comparisons"]["locked"] == d["scores"]["both"]
        and s["comparisons"]["content"] == d["scores"]["pool_only"],
        "Invalid key ablation",
    )
    l = doc["learning"]
    cases = list(
        itertools.product(
            (22611, 22612, 22613), ("plain", "sliced", "supply", "both"), ("action", "blind")
        )
    )
    check(
        [(r["seed"], r["variant"], r["model"]) for r in l["results"]] == cases
        and all(r["training"]["updates"] == 32 and r["pairs"] == 16 for r in l["results"])
        and l["active_model"] is None
        and not l["robot_fits"],
        "Incomplete learning comparison",
    )
    for r in l["results"]:
        if r["model"] == "blind":
            check(r["ties"] == 16 and r["null_pair_mse"] == 0, "Action leak")
    p, b = doc["reset"], doc["stream"]
    heads = read(base / "heads.json")
    check(
        p["assigned"] == len(p["items"]) == len(heads) == len(b["records"]) == b["assigned"] == 42
        and p["parents"] == 3
        and not any(
            [
                b["decision_authority"],
                b["physical_claim"],
                b["robot_fits"],
                p["seat"],
                p["recorded_task_commands_used"],
            ]
        ),
        "Role drift",
    )
    choices = Counter()
    for i, (r, f, head) in enumerate(zip(p["items"], b["records"], heads, strict=True)):
        path = base / "journals" / f"{i:02d}.jsonl"
        records = parent.read_journal(path, p["model"], head)
        ix = parent.check_command(
            records,
            dict(r, values=r["diagnostic"]["values"]),
            p["model"],
            p["actor"],
            nominal=True,
            neural=True,
        )
        check(
            f["view"] == r["observation"]
            and f["status"] == "checked"
            and len(f["seeds"]) == 3
            and all(y["error"] == 0 for y in f["seeds"]),
            "Inconsistent recurrent state",
        )
        choices[str(ix)] += 1
    check(
        dict(choices) == p["choices"] and p["mock_writes"] == p["predicted"] == b["checked"] == 42,
        "Different denominator",
    )
    rev = doc["revision"]
    arms = {"FORECAST", "FIXTURE", "SCORE", "DYNAMICS", "EXTEND"}
    check(
        set(rev["fits"]) == arms
        and set(rev["admission"]["candidates"]) == arms | {"KEEP"}
        and rev["admission"]["status"] == "INSUFFICIENT"
        and rev["admission"]["rejections"]
        and rev["disposition"] == "KEEP"
        and rev["parent"] == rev["active"] == rev["admission"]["active"]
        and rev["real_rq3"] == rev["selection"] == rev["verification"] == "NOT RUN"
        and not rev["discovery_credit"]
        and not rev["deployment"],
        "Invalid admission",
    )
    for arm, row in rev["fits"].items():
        r = row["report"]
        check(
            sha(serial(r)) == row["receipt"]
            and r["parent"] == rev["parent"]
            and r["arm"] == arm
            and r["changed_parameters"] > 0
            and r["charged"] == 8
            and r["role"] == "repair_fit"
            and not r["c1_ready"],
            "Substituted fit",
        )
    check(
        rev["hand_export"]["modules"] == ["core", "extra"]
        and rev["hand_export"]["test_only"]
        and set(rev["locks"])
        == set(rev["access"])
        == {"old_detail", "scene", "restricted", "shuffled"},
        "Dropped comparison or cross-pool information",
    )
    tree = rev["integrated"]
    check(
        len(tree["cases"]) == len(tree["bounds"]) == tree["held"] == 12
        and not tree["independent_outcomes"]
        and not tree["eligible_physical_decisions"],
        "Unbound planning",
    )
    for pair, limits in zip(tree["cases"], tree["bounds"], strict=True):
        check(
            len({x["transition"] for x in pair.values()}) == 1
            and set(pair)
            == {"old_prior", "old_revised", "expanded_prior", "expanded_revised", "lower", "upper"},
            "Unmatched attribution",
        )
        check(
            limits["low"] == pair["lower"]["values"] and limits["high"] == pair["upper"]["values"],
            "Bound detached",
        )
        for x in pair.values():
            eligible = [i for i, v in enumerate(x["values"]) if v is not None and v > 0]
            check(
                x["winner"] == max(eligible, key=x["values"].__getitem__, default=None),
                "Changed winner",
            )
        for k in ("expanded_prior", "expanded_revised"):
            for l, u, a in zip(limits["low"], limits["high"], pair[k]["values"], strict=True):
                check(
                    (l is u is a is None) or l - 1.0e-12 <= a <= u + 1.0e-12,
                    "Impossible fixed-factor value",
                )
    check(
        sum(x["legal"] == 2 for x in tree["bounds"]) == tree["multiple"] == 10
        and all(x["gap"] > 0 for x in tree["bounds"] if x["legal"] == 2)
        and tree["possible"] == tree["changed_by_refinement"] == 0,
        "Invalid margin claim",
    )
    check(
        rev["old_detail"]["eligible"] == rev["old_detail"]["matching_labels"] == 21
        and rev["access"]["scene"]["conditional"] == rev["access"]["old_detail"]["conditional"]
        and all(doc[k]["physical_starts"] == 0 for k in CASES if k != "stream"),
        "Unsupported research claim",
    )
    return dict(
        reports=len(CASES),
        neural_fixtures=len(cases),
        station=56,
        starts=42,
        mock_writes=42,
        new_motion=0,
        robot_fits=0,
        disposition="KEEP",
        real_RQ3="NOT RUN",
        phase_E="SEALED",
    )


def inspect_pool(base):
    r = read(base / "pooling.json")
    cfg = ROOT / "plans/revision-v226-integration-pooling.json"
    check(
        sha(cfg) == r["protocol"]
        and read(cfg)["prior_diagnostic"] == sha(base / "diagnosis.json")
        and not any(read(cfg)["permissions"].values()),
        "Unbound follow-up",
    )
    check(
        [x["seed"] for x in r["parents"]] == [22501, 22502, 22503]
        and all(
            x["exact"] == x["tested"] == 16
            and x["legacy_pool_exact"]
            and x["max_error"] == 0.0
            and x["gradient_norm"] > 0
            and x["locked"] == 8
            for x in r["parents"]
        )
        and not any([r["enrolled"], r["promoted"], r["measurements"], r["model_selection"]]),
        "Changed initialization evidence",
    )
    return sum(x["exact"] for x in r["parents"])


def validate(full=False):
    verify_seal()
    stats = inspect(OUT)
    stats["generated_pooling_checks"] = inspect_pool(OUT)
    if full:
        from training.revision_v226_integration.run import reproduce

        from training.revision_v226_integration.pooling import audit

        reproduce(OUT)
        check(serial(audit()) == (OUT / "pooling.json").read_bytes(), "Changed follow-up replay")
    return dict(stats, full_reproduction=full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    print(json.dumps(validate(parser.parse_args().full), sort_keys=True))
