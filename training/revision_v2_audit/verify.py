"""Portable independent readback for the diagnostic report. Standard library only."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/"reports/revision-v2-diagnosis-20261214"
PARENT=ROOT/"reports/revision-v2-20261214"


def read(name,folder=HERE):
    return json.loads((folder/(name+".json")).read_text())


def verify(ok,reason):
    if not ok:
        raise ValueError(reason)


def main():
    motor=read("motor")
    shots=[x for ids in motor["videos"].values() for x in ids]
    issued={r['slot']:r['ticks'] for r in motor['replay']['records']}
    verify(len(motor['videos'])==6 and len(set(shots))==len(shots)==10,"Video sources")
    verify(len(issued)==52 and sum(issued.values())==28786 and sum(issued[s] for s in shots)==5684,"Command count")
    verify(all(sum(v['n'] for v in r['stages'])==issued[r['slot']] for r in motor['records']),"Dispatch")
    verify(all(k[-2:]==[0.,0.] for r in motor["replay"]["records"] for k in r["skills"]),"Actor discrepancy")
    data=read("sensor")
    rows=data["rows"]
    ids={r["slot"]:r for r in rows}
    phys=read("scoring-only")
    verify(len(ids)==len(rows)==794 and ids.keys()==phys.keys(),"Feedback scope")
    verify(sum(t is not None for t in phys.values())==506,"Settlement count")
    def group(role):
        return [r for r in rows if r['role']==role]
    for role,raw,clear in (("actor_valid-05",9,6),("actor_valid-06",7,7),("actor_qualify",13,10)):
        batch=group(role)
        wins=[r for r in batch if r['original']]
        verify(len(wins)==raw and sum(r['end_gap']>=45 and r['tip_mm']>=90 for r in wins)==clear,"Gap replay")
        verify(sum(bool(phys[r['slot']] and phys[r['slot']]['success']) for r in batch)==clear,"Full score")
    screen=data["screens"]["actor_qualify-0-6"]
    verify(screen["original"]["metrics"]["screen"] and not screen["later"]["metrics"]["screen"],"Gate effect")
    for name,key in (('actor_valid-0-4','actor_valid-4-8'),):
        a,b=(data["screens"][n] for n in (name,key))
        verify(a["original"]["validation_rank"]>b["original"]["validation_rank"] and
               a["later"]["validation_rank"]<b["later"]["validation_rank"],"Rank effect")
    judge=group("judge_valid")
    verify(len(judge)==24 and all(r['visual']==r['blind'] for r in judge),"Original review")
    verify(sum(r["visual"]=="m" and r["area"][0]==0 for r in judge)==16,"Missing hard negatives")
    transfer=group("judge_transfer")
    verify(Counter(r["status"] for r in transfer)==dict(sensor_fault=14,lift_failed=1,
              abort_limit_withdrawal=4,withdrawn=5),"Transfer flow")
    cases=[r for r in transfer if r["status"]=="withdrawn"]
    verify(Counter(r["blind"]+r["visual"] for r in cases)==dict(su=3,mm=2),"Blind review")
    verify(all(not phys[r["slot"]]["success"] for r in cases),"External transfer verdict")
    verify(all(phys[r["slot"]]["bottom_height_spread_mm"]>6.6 and
               max(phys[r["slot"]]["excess_xy_mm"])>4 for r in cases if r['visual']=='u'),"Perches")
    verify(sum('hand' in r and r['hand'].get('rejection')=='depth_out_of_domain' for r in transfer)==14,
           "Invalid depth")
    verify(sum(r['hand']['spans'][1]>=-20 for r in transfer if r["status"]=="sensor_fault")==1,"Pixel range")
    causes=read("causes")
    verify(sum(r.get("guard_jaw_only",False) for r in causes if r["role"]=="judge_transfer")==4,"Transfer guard")
    for role,expected in (("B_old_fit",(27,10,14)),("B_old_valid",(9,4,5)),("select",(6,8,4))):
        opened=[r for r in causes if r['role']==role and r['opening']]
        counts=(sum(r['later'] is True for r in opened),sum(r['reclosed'] for r in opened),
                sum(r["status"]=="abort_limit_withdrawal" for r in opened))
        verify(counts==expected and len(opened)==sum(expected),"Failure decomposition")
    actor=read('actor')
    verify(sum(r['n'] for r in actor['actor'])==5638 and all(r['max_cmd_discrepancy']==0 for r in actor['actor']),
        "Matched motor replay")
    fixture=read('fixture')
    plans=fixture["choice"]
    verify(plans["n"]==len(plans["rows"])==16 and all(r["choice"]==r["swap"] for r in plans["rows"]),
        "Choice swaps")
    for seed,t in fixture["B_old_valid"]["models"].items():
        verify(t['layers']['V']['larger']==24 and t['effect']['nest']['flips']==0 and
            t['effect']['nest']['joint']<0.00014 and actor['reader'][seed]['patch']['joint']>.19,"Channel sensitivity")
    px=[x for x in read("sensitivity") if not x["brightness"]]
    verify(len(px)==12 and sum(x['wrist']['flips'] for x in px)==100 and sum(x['nest']['flips'] for x in px)==0,
        "Registration sensitivity")
    progress=read("progress")
    for path,key in (("plans/revision-v2-progress-shadow.json","plan"),("training/revision_v2_progress/model.py","implementation")):
        verify(sha256((ROOT/path).read_bytes()).hexdigest()==progress[key],"Changed pilot")
    splits=sum(progress["roles"].values(),[])
    verify(len(splits)==len(set(splits))==140 and all(ids[k]['role']=='demo_fit' for k in splits),"Pilot roles")
    verify(Counter(x['choices']['both'] for x in progress["rows"])==
           dict(grasp=28,carry=15,place=12,stop=27,abstain=30),"Selector outcomes")
    verify(progress["multi_supported"]==0 and progress["metrics"]["direct"]["matches"]==112,"Recognition")
    shadow=read("progress-transfer")
    verify(len(shadow["judge_transfer"]["queries"])==76 and all(r['decision']['option']=='abstain'
            for r in shadow["judge_transfer"]["queries"]),"Transfer abstentions")
    cmd=read("progress-commands")
    verify(len(cmd['rows'])==188 and sum(r["exact"] is True for r in cmd["rows"])==89 and
           all(r["exact"] is not False for r in cmd["rows"]),"Shadow dispatch")
    for doc in (HERE/"README.md",ROOT/"REVISEWAM_2_0_2_PROGRESS_ADDENDUM.md"):
        for target in re.findall(r"\]\(([^)]+)\)",doc.read_text()):
            if target.startswith("https://"):
                continue
            verify((doc.parent/target.split('#')[0]).is_file(),"Broken local link "+target)
    print("Verified 52 policy replays, 794 records, 506 settled pairs, fixture controls, progress and local links.")


if __name__=="__main__":
    main()

