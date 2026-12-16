"""Closed, offline replay. Every case runs in its own process. No motion entry point."""

import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from training.revision_v22.contracts import ROOT, check, load, publish, serial, digest
from .provenance import plan

REPORT = ROOT / "reports/revision-v226-20261216"
CASES = (
    "provenance",
    "role_budget",
    "capacity_witness",
    "shortcut_replay",
    "opportunity",
    "readiness",
    "control_replay",
    "effect_probe",
    "reset",
    "stability",
    "fixture_probe",
    "route_probe",
    "planner",
    "attribution",
    "probes",
    "rehearsal",
    "repair_fit",
    "discovery_probe",
)
ENTRY = {"opportunity": "synthetic_report", "rehearsal": "run_rehearsal", "control_replay": "run"}
JOURNALS = {"control_replay": ("receipts", "model"), "reset": ("records", "identity")}


def case(name, out):
    check(name in CASES, "Unknown audit")
    plan()
    check(not (out / f"{name}.json").exists(), "Already recorded")
    fn = getattr(importlib.import_module("." + name, __package__), ENTRY.get(name, "audit"))
    kwargs = {"journal_dir": out / "journals" / name} if name in JOURNALS else {}
    result = fn(out) if name in ("stability", "fixture_probe") else fn(**kwargs)
    if kwargs:
        heads = []
        for row in result[JOURNALS[name][0]]:
            heads.append({key: row.pop(key) for key in ("head", "patch_head") if key in row})
        publish(out / "journals" / f"{name}.json", heads)
    publish(out / f"{name}.json", result)
    print(name, digest(serial(result)), flush=True)


def run(out, names):
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="22601",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for name in names:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "training.revision_v226.run",
                "--case",
                name,
                "--out",
                str(out.resolve()),
            ],
            env=env,
            cwd=ROOT,
            check=True,
        )


def verify_journals(root):
    from .journal import check_complete

    total = 0
    for name, (rows, model) in JOURNALS.items():
        result = load(root / f"{name}.json")
        heads = load(root / "journals" / f"{name}.json")
        check(len(heads) == len(result[rows]) == 32, "Missing commands")
        for i, (row, links) in enumerate(zip(result[rows], heads, strict=True)):
            expected = {"head"} if name == "reset" else {"head", "patch_head"}
            check(links.keys() == expected, "Changed perturbation inventory")
            for k, head in links.items():
                suffix = "" if k == "head" else "-patch"
                p = root / "journals" / name / f"{i:02d}{suffix}.jsonl"
                rec = check_complete(p, result[model], head)
                d = rec[0]["data"]
                if k == "head":
                    check(
                        row["decision"] == digest(serial(d))
                        and row["observation"] == d["observation"],
                        "Decision detached from evidence",
                    )
                if d["selected"] is not None:
                    check(
                        d["wire"] == row["wire"] and rec[1]["data"]["target"] == row["target"],
                        "Proposal detached from receipt",
                    )
                total += 1
    return total


def reproduce(root=REPORT):
    with TemporaryDirectory(prefix="rw226-check-") as temp:
        out = Path(temp)
        run(out, CASES)
        check(verify_journals(out) == 96, "Truncated replay")
        for name in CASES:
            file = name + ".json"
            check((root / file).read_bytes() == (out / file).read_bytes(), "Replay changed " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="Fresh directory, write once per case"
    )
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--only", nargs="+", choices=CASES)
    args = parser.parse_args()
    if args.case:
        case(args.case, args.out)
    else:
        run(args.out, args.only or CASES)
