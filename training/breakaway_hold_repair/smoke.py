"""Blind terminal review and fixed physical checks for the eight smoke trials."""
import argparse

from training.guide_reversal.review import completed, pool_review, terminal_labels, terminal_paths

from .common import OUT, digest, log, read, seal, verify, write
from .diagnose import hand_view
from .protocol import load_stage


def stage(folder):
    if not hasattr(pool_review,"stage"):
        raise RuntimeError("Production terminal reviewer unavailable")
    scoring=folder/"scoring"
    pool_review.stage(folder)
    panels=sorted(str(p.relative_to(scoring)) for p in (scoring/"blind-review").glob("panel-*.png"))
    write(scoring/"blind-review-input.json",seal(scoring,["blind-review-key.json",*panels]))


def smoke_gate(rows):
    checks={label:all(row[key] for row in rows) for label,key in
            (("all_lifted","lifted"),("all_arrived","arrived"),("all_readable","readable"))}
    by_command={hold:{row["setting"]:row for row in rows if row["grasp_offset_mm"]==hold}
                for hold in (-34,4,8,32)}
    for hold,threshold,side in ((-34,440,1),(32,340,-1)):
        pair=by_command[hold].values()
        checks[f"hold_{hold}_both_missed"]=all(row["label"]=="missed" for row in pair)
        checks[f"hold_{hold}_visible_top_y"]=all(
            row["top_y"] is not None and side*(row["top_y"]-threshold)>=0 for row in pair)
    candidates=[]
    for hold in (4,8):
        pair=by_command[hold]
        if pair["OI"]["label"]=="missed" and pair["IO"]["label"]=="seated" and all(
            row["top_y"] is not None for row in pair.values()
        ):
            distance=abs(sum(row["top_y"] for row in pair.values())/2-365)
            candidates.append((distance,hold))
    checks["mid_pattern_available"]=bool(candidates)
    passed=all(checks.values())
    return dict(passed=passed,checks=checks,eligible_mid_candidates=[
        dict(hold_mm=hold,distance_to_target_px=distance) for distance,hold in sorted(candidates)],
        mid_hold_mm=min(candidates)[1] if passed else None)


def summaries(folder,sessions):
    published=terminal_labels(folder,sessions)
    rows=[]
    for job in sessions[0]["jobs"]:
        tid=job["trial_id"]
        trial=folder/"trials"/tid
        record=read(trial/"record.json")
        audit=read(folder/"audit/trials"/tid/"audit_meta.json")
        _,_,visual=hand_view(trial/"arrival-wrist.png")
        label=published[tid]
        rows.append(dict(job,label=label,lifted=audit["lifted_encoder"],arrived=record["arrived_encoder"],
                         readable=label!="unknown",**visual))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("stage","publish","verify"))
    args=parser.parse_args()
    log("smoke")
    folder,_,sessions=load_stage("smoke")
    completed(folder,sessions)
    if args.phase=="stage":
        stage(folder)
    elif args.phase=="publish":
        verify(folder/"scoring",read(folder/"scoring/blind-review-input.json"))
        pool_review.publish(folder,terminal_paths(folder))
        terminal_labels(folder,sessions)
    else:
        rows=summaries(folder,sessions)
        result=dict(smoke_gate(rows),trials=rows,review_sha256=digest(folder/"scoring/review-receipt.json"))
        write(OUT/"results/smoke.json",result)
        print({k:v for k,v in result.items() if k!="trials"},flush=True)
        if not result["passed"]:
            raise SystemExit(1)
