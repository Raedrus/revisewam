"""Independent Stage 2 count check and flat developer tables. No simulation or fitting."""
from collections import Counter
import csv
import io
import json
from statistics import mean

from training.revision_stage2.protocol import ROOT, OUT, read, verified_choices, verify_plan
from training.revision_study.receipts import digest, verify, publish
from training.revision_stage2.verify_execution import verify_execution

REPORT = ROOT / "reports/revision-study-stage2-20261212"
ARMS = ("structured","direct","direct_aux","incumbent")
DECISION = "be69fa9a44df48c1cd2a3d265a28d5e18f4d37b85c57d2c45f51bd4e080e4d87"


def save(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    dest = REPORT / name
    if dest.exists():
        if dest.read_bytes() != buf.getvalue().encode():
            raise ValueError(f"Readback mismatch for {name}")
    else:
        publish(dest, buf.getvalue().encode())


def run():
    manifest = verify_plan()
    decision_hash, predictions = verified_choices(manifest)
    closed = read(OUT/"closed.json")
    if decision_hash != DECISION or closed["evaluation"] != digest(OUT/"evaluated.sha256.json"):
        raise ValueError("Unexpected run")
    verify(OUT,read(OUT/"evaluated.sha256.json"))
    data = read(OUT/"results/diagnosis.json")
    substituted = {j["scene_id"]:j["observed"] for j in read(OUT/"results/rows.json")}
    jobs = verify_execution(OUT,manifest,decision_hash)
    jobs.sort(key=lambda j:(j["reset"],j["side"],j["lip"],j["pickup_condition"]))
    physical, decisions = [], []
    arms = Counter()
    for j in jobs:
        sid = j["scene_id"]
        pred = predictions["scenes"][sid]
        meta = {k:j[k] for k in ("reset","session_id","scene_id","side","lip","pickup_condition")}
        outcomes = dict(zip(manifest["commands"],j["status"],strict=True))
        possible = "seated" in outcomes.values()
        for i,mm in enumerate(manifest["commands"]):
            tid=j["branches"][str(mm)]
            verdict=read(OUT/f"audit/trials/{tid}/ground-truth.json")["verdict"]
            event=j["outcomes"][i]
            physical.append(dict(**meta,trial_id=tid,command_mm=mm,order=j["order"].index(mm)+1,
                lifted=event["lifted"],arrived=event["arrived"],start_q_delta=event["max_start_joint_delta"],
                start_rgb_delta_mm=event["start_tab_rgb_delta_mm"],status=outcomes[mm],**verdict["checks"],
                open_gap_m=verdict["finger_gap_m"],tip_z_m=verdict["tip_z_m"],
                max_bottom_clearance_mm=verdict["max_bottom_clearance_mm"],opportunity=possible))
        for seed,models in pred["seeds"].items():
            for arm in ARMS:
                scores = models[arm]
                choice = scores["choices"]["weighted"]
                success = int(outcomes[choice]=="seated")
                arms[seed,arm] += success
                obs = substituted[sid].get(seed) if arm in ("structured","incumbent") else None
                alternate = obs["choices"]["weighted"] if obs else None
                delta = int(outcomes[alternate]=="seated")-success if obs else None
                decisions.append(dict(**meta,seed=seed,arm=arm,command_mm=choice,success=success,
                      opportunity=possible,regret=int(possible)-success,selected_score=max(scores["weighted"]),
                      seat_only_mm=scores["choices"]["seat"],observed_mm=alternate,d_sub=delta,
                      gap_rule_mm=pred["references"]["gap_aware"],rigid_mm=pred["references"]["rigid"]))
    if len(physical)!=54 or len(decisions)!=216 or len({r["trial_id"] for r in physical})!=54:
        raise ValueError("Unexpected panel size")
    for (seed,arm),success in arms.items():
        expected = data["seeds"][seed][arm]
        group = [r for r in decisions if r["arm"]==arm and r["seed"]==seed]
        if (success!=expected["weighted"]["successes"] or
                sum(r["regret"] for r in group)!=expected["weighted"]["regret_count"]):
            raise ValueError("Count mismatch")
        if arm in ("structured","incumbent"):
            d = Counter(r["d_sub"] for r in group)
            if (d[1],d[-1])!=(expected["substitution"]["rescues"],expected["substitution"]["harms"]):
                raise ValueError("Substitution mismatch")
    for other in ("direct","direct_aux"):
        block_effects=[]
        for reset in range(3):
            rates = [mean(r["success"] for r in decisions if r["reset"]==reset and r["arm"]==arm)
                     for arm in ("structured",other)]
            block_effects.append(rates[0]-rates[1])
        if abs(mean(block_effects)-data["paired"][other]["weighted"]["delta"])>1e-12:
            raise ValueError("Block contrast mismatch")
    save("executions.csv",physical)
    save("choices.csv",decisions)
    print(json.dumps(dict(counts=data["counts"], references=data["references"],
          choices={a:[arms[str(s),a] for s in range(3)] for a in ARMS},
          max_start_rgb_delta_mm=max(r["start_rgb_delta_mm"] for r in physical if r["start_rgb_delta_mm"] is not None),
          per_condition={str(k):v for k,v in Counter((r["side"],r["lip"],r["pickup_condition"],r["command_mm"])
                         for r in physical if r["status"]=="seated").items()}),indent=2))


if __name__=="__main__":
    run()
