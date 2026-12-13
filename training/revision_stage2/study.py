"""Seal the panel and replay all choices independently before allowing motion."""
import argparse
import time

import cv2
import torch

from training.fixture_b_zeroshot.common import seal
from training.revision_study.contracts import COMMANDS
from training.revision_study.receipts import digest, verify, write
from .protocol import (ROOT, OUT, CODE, PILOT, PILOT_HASH, read, verify_plan, verify_start,
                       verified_choices, decision_members)
from .predict import load_panel, predict, observed
from .verify_execution import verify_execution
from .diagnose import diagnose


def lock():
    manifest = verify_plan()
    if (OUT/"audit/attempts").exists() or (OUT/"decisions-issued.json").exists():
        raise ValueError("Already issued or executed")
    starts = {j["scene_id"]: verify_start(j) for j in manifest["scenes"]}
    if len(starts) != len(manifest["scenes"]) or set(starts) != {p.name for p in (OUT/"starts").iterdir()}:
        raise ValueError("Start population mismatch")
    panel = load_panel()
    files = [*CODE.rglob("*.py"), PILOT/"complete.json", *PILOT.glob("seed-*/models/*.pt"),
             *(ROOT/"outputs/wm-full-v1").glob("seed_*/bundle.pt"),
             *(ROOT/"outputs/breakaway-hold-repair-v3/models/rvq-v3").glob("*.pt")]
    files += [folder/"receipt.json" for folder in starts.values()]
    hashes = seal(ROOT, sorted(p.relative_to(ROOT) for p in files))
    hashes.update(read(OUT/"precommit.json")["sources"])
    hashes.update(read(PILOT/"sources.json"))
    verify(ROOT, hashes)
    write(OUT/"lock.json", dict(files=hashes, pilot=PILOT_HASH, precommit=digest(OUT/"precommit.sha256.json"),
          manifest=digest(OUT/"manifest.json"), commands_mm=list(COMMANDS), primary="weighted",
          teachers={str(s):entry.teacher.provenance for s,entry in panel.items()},
          frozen_at_ns=time.time_ns(), purpose="development", controller="training/rack_skills.py",
          evaluator="training/fixture_seat_evaluation/terminal.py"))
    print("Locked cohort, controller, evaluator, models, acquisition and scoring sources", flush=True)


def forecast(manifest, panel):
    return dict(commands_mm=list(COMMANDS), primary="weighted",
                scenes={j["scene_id"]:predict(panel, verify_start(j), j["carry_goal_pose"])
                        for j in manifest["scenes"]})


def issue():
    manifest = verify_plan()
    lock_record = read(OUT/"lock.json")
    verify(ROOT, lock_record["files"])
    if lock_record["precommit"] != digest(OUT/"precommit.sha256.json") or (OUT/"audit/attempts").exists():
        raise ValueError("Invalid lock or execution started")
    panel = load_panel()
    write(OUT/"decisions-issued.json", dict(issued_ns=time.time_ns(), scene_count=len(manifest["scenes"]),
                                           lock_sha256=digest(OUT/"lock.json")))
    decisions = forecast(manifest,panel)
    write(OUT/"decisions.json",decisions)
    write(OUT/"decisions.sha256.json",seal(OUT,decision_members(manifest)))
    print("Decision seal",verified_choices(manifest)[0],flush=True)


def replay():
    manifest = verify_plan()
    decision_hash, decisions = verified_choices(manifest)
    if (OUT/"audit/attempts").exists():
        raise ValueError("Execution has already started")
    if forecast(manifest,load_panel()) != decisions:
        raise ValueError("Independent CPU readback changed a prediction")
    write(OUT/"independent-readback.json", dict(decision_hash=decision_hash, exact=True,
          scenes=len(manifest["scenes"]), seeds=manifest["seeds"], verified_ns=time.time_ns()))
    print("Exact independent pre-execution readback passed",flush=True)


def collect():
    manifest = verify_plan()
    decision_hash, choices = verified_choices(manifest)
    check = read(OUT/"independent-readback.json")
    if check["decision_hash"] != decision_hash or not check["exact"]:
        raise ValueError("Unverified choices")
    jobs = verify_execution(OUT, manifest, decision_hash)
    panel = load_panel()
    rows = []
    for job in jobs:
        scene = job["scene_id"]
        issued = choices["scenes"][scene]
        folder = verify_start(job)
        goal = job["carry_goal_pose"]
        trials = [OUT/"trials"/job["branches"][str(c)] for c in COMMANDS]
        times = [read(OUT/"audit/attempts"/job["branches"][str(c)]/"receipt.json")["started_ns"]
                 for c in job["order"]]
        if times != sorted(set(times)) or times[0] <= check["verified_ns"]:
            raise ValueError("Out-of-order execution or premature attempt")
        if all(o["arrived"] for o in job["outcomes"]):
            replacement = observed(panel,folder,goal,trials,issued)
        else:
            if predict(panel,folder,goal) != issued:
                raise ValueError("Pre-pickup replay changed")
            replacement = {}
        rows.append(job | issued | dict(observed=replacement))
    return rows, diagnose(rows)


def evaluate(reproduce):
    root = OUT/"results"
    if reproduce:
        verify(OUT,read(OUT/"evaluated.sha256.json"))
    rows, result = collect()
    if reproduce:
        if read(root/"rows.json") != rows or read(root/"diagnosis.json") != result:
            raise ValueError("Diagnostic readback failed")
        write(OUT/"closed.json",dict(verified_ns=time.time_ns(), evaluation=digest(OUT/"evaluated.sha256.json"),
              unchanged_incumbent=True, physical_counts=result["counts"], purpose="development"))
        print("Exact reproduction in a fresh process")
    else:
        write(root/"rows.json",rows)
        write(root/"diagnosis.json",result)
        files = [root/"rows.json",root/"diagnosis.json",OUT/"decisions.sha256.json",OUT/"independent-readback.json",
                 *sorted((OUT/"logs").glob("*")), *sorted((OUT/"audit/attempts").glob("*/receipt.json"))]
        write(OUT/"evaluated.sha256.json",seal(OUT,[p.relative_to(OUT) for p in files]))
    print(result["counts"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","issue","replay","evaluate","reproduce"))
    step=parser.parse_args().stage
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if step in ("evaluate","reproduce"):
        evaluate(step=="reproduce")
    else:
        {"lock":lock,"issue":issue,"replay":replay}[step]()
