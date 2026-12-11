"""Seal all locked branch predictions before terminal review and join them once."""
import argparse
from collections import Counter
import sys

import torch

from training.guide_reversal.model_eval import Samples, metrics, score
from training.guide_reversal.observations import load_observation
from training.guide_reversal.review import completed

from .collect import gate
from .fit import assert_ties, load_head
from .protocol import ARMS, OUT, PYTHON, SEEDS, SELECT, load_stage, read, record_command, seal, verify, write


class UnlabeledSamples(Samples):
    def __init__(self, folder, ids):
        self.ids = ids
        self.index = {tid: i for i,tid in enumerate(ids)}
        views = [load_observation(folder / "trials" / tid) for tid in ids]
        self.nest, self.wrist, self.fingers = (torch.stack([getattr(view,name) for view in views])
                                                for name in ("nest","wrist","fingers"))
        self.labels = [None]*len(ids)


def reserve(path):
    write(path, {"issued": True})


def predict(device):
    gate("locked")
    folder, _, sessions = load_stage("locked")
    completed(folder,sessions)
    if (folder / "scoring/blind-review").exists() or list((folder / "trials").glob("*/labels.json")):
        raise ValueError("Locked terminal review began before prediction seal")
    reserve(OUT / "locked-prediction-issued.json")
    trials = []
    for session in sessions:
        for job in session["jobs"]:
            record = read(folder / "trials" / job["trial_id"] / "record.json")
            trials.append(dict(job,session_id=session["session_id"],arrived=record["arrived_encoder"],
                               label="unknown"))
    blocks = [dict(session_id=session["session_id"], lip_x_mm=32, magnitude_set_mm=[24,35], direction=None)
              for session in sessions]
    samples = UnlabeledSamples(folder,[row["trial_id"] for row in trials])
    template = dict(scheduled_resets=len(sessions),selection=SELECT,trials=trials,comparison_results=blocks)
    predictions = {arm:{} for arm in ARMS}
    for seed in SEEDS:
        for arm in ARMS:
            bundle,head = load_head(seed,arm,device)
            ranking = score(head,template,samples,samples.grip_codes(bundle["reader"],device))
            if arm=="nest-only":
                assert_ties(ranking)
            predictions[arm][str(seed)] = {key:ranking[key] for key in (
                "blocks","setting_orderings","trials","model_reversals")}
    write(OUT / "locked-predictions.json",predictions)
    names=["locked-predictions.json","locked-prediction-issued.json","models/selection.json",
           "locked/manifest.sha256.json",*[
            f"locked/audit/attempts/{row['trial_id']}/receipt.json" for row in trials]]
    write(OUT / "locked-predictions.sha256.json",seal(OUT,names))


def join():
    gate("locked")
    verify(OUT,read(OUT / "locked-predictions.sha256.json"))
    folder, _, sessions = load_stage("locked")
    completed(folder,sessions)
    physical = read(OUT / "results/locked-physical.json")
    from training.guide_reversal.review import terminal_labels
    published = terminal_labels(folder,sessions)
    reserves = OUT / "results/locked-score-issued.json"
    reserve(reserves)
    map_labels = {"seated":1,"missed":0,"unknown":None}
    if any(published[row["trial_id"]] != row["label"] for row in physical["trials"]):
        raise ValueError("Physical join disagrees with published terminal labels")
    physical_blocks = {row["session_id"]:row for row in physical["comparison_results"]}
    arms = read(OUT / "locked-predictions.json")
    retention = read(OUT / "results/development-scores.json")["arms"]
    for arm in ARMS:
        for seed,result in arms[arm].items():
            for row in result["trials"]:
                row["label"] = published[row["trial_id"]]
            for row in result["blocks"]:
                evidence = physical_blocks[row["session_id"]]
                eligible = evidence["direction"]==["OI","IO"]
                row.update(evidence, prescribed_physical_reversal=eligible,
                           joint_reversal=eligible and row["model_reversal"])
            joint = sum(row["joint_reversal"] for row in result["blocks"])
            support = physical["strict_reversal_comparisons"]
            rows = result["trials"]
            result.update(scheduled_blocks=8, joint_reversals=joint, physical_reversals=support,
                          conditional_accuracy=joint/support if support else None,
                          old_development=retention[arm][seed]["old_development"],
                          class_counts=dict(Counter(row["label"] for row in rows)),
                          branch_metrics=metrics([map_labels[row["label"]] for row in rows],
                                                 [row["seat_probability"] for row in rows]))
            result["settings_metrics"] = {}
            for setting in ("OI","IO"):
                cell = [row for row in rows if row["setting"]==setting]
                result["settings_metrics"][setting] = metrics([map_labels[row["label"]] for row in cell],
                                                                [row["seat_probability"] for row in cell])
    paired = {str(seed):{ref:arms["vq"][str(seed)]["joint_reversals"]-arms[ref][str(seed)]["joint_reversals"]
                        for ref in ("original","original-only")} for seed in SEEDS}
    passed = physical["passed"] and sum(row["joint_reversals"]>=6 for row in arms["vq"].values())>=2
    write(OUT / "results/locked-scores.json",dict(passed=passed, physical_supported=physical["passed"],
                                                 physical_reversals=physical["strict_reversal_comparisons"],
                                                 arms=arms, paired_gains=paired))
    print(passed,paired,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("predict","join"))
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    record_command(OUT,[PYTHON,"-m","training.known_geometry_vq.locked",*sys.argv[1:]])
    torch.set_num_threads(1)
    if args.command=="predict":
        predict(torch.device(args.device))
    else:
        join()
