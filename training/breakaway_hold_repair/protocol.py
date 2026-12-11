"""Plan the fresh reset blocks and freeze each collection before launch."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import random

from training.guide_reversal.protocol import groups
from training.known_geometry_vq.protocol import ids, prior_identities

from .common import (ARCHIVE, BOUNDS, COMMANDS, GOAL, KNOWN, OUT, QUALIFICATION, ROOT,
                     SETTINGS, STOP_GAPS, digest, log, read, seal, verify, write)

CODE = Path(__file__).resolve().parent
STAGES = {"smoke": (471900,1), "extra_train":(471901,8), "dev_5hold":(471902,4)}
COUNTS = {"smoke":8, "extra_train":48, "dev_5hold":40}


def key(*items):
    return sha256(repr(("breakaway-hold-repair-v1",*items)).encode()).hexdigest()[:20]


def holds(stage, mid):
    if stage=="smoke":
        return (-34,4,8,32)
    if mid not in (4,8):
        raise ValueError("Expanded holds require the smoke-selected intermediate hold")
    return (-34,mid,32) if stage=="extra_train" else (-34,-12,mid,12,32)


def design(stage, mid=None):
    seed,n=STAGES[stage]
    rng=random.Random(seed)
    sessions=[]
    for block in range(n):
        ident=key(seed,block)
        jitter=[round(rng.uniform(-bound,bound),3) for bound in BOUNDS]
        jobs=[]
        for (setting,(neg,pos)),hold in product(SETTINGS.items(),holds(stage,mid)):
            jobs.append(dict(trial_id=key(ident,setting,hold),group=key(ident,hold),
                             side="right",carry_goal_pose=GOAL,reset_jitter=jitter,lip_x_mm=32,setting=setting,
                             negative_guide_abs_mm=neg,positive_guide_abs_mm=pos,magnitude_set_mm=[24,35],
                             grasp_offset_mm=hold))
        rng.shuffle(jobs)
        sessions.append(dict(session_id=ident,split=stage,jobs=jobs))
    rng.shuffle(sessions)
    return sessions


def pickup_design():
    seed=471904
    rng=random.Random(seed)
    scenes=[]
    for block in range(4):
        jitter=[round(rng.uniform(-bound,bound),4) for bound in (3.5,6.,8.)]
        for (setting,position),(condition,gap) in product(SETTINGS.items(),STOP_GAPS.items()):
            ident=key(seed,block,setting,condition)
            order=list(COMMANDS)
            rng.shuffle(order)
            scenes.append(dict(scene_id=ident,reset=block,setting=setting,pickup_condition=condition,
                               stop_gap_mm=gap,reset_jitter=jitter,lip_x_mm=32,guide_magnitudes_mm=list(position),
                               order=order,branches={str(hold):key(ident,hold) for hold in COMMANDS}))
    rng.shuffle(scenes)
    return dict(count=72,randomization_seed=seed,scenes=scenes)


def prior(*, include_smoke):
    inherited,paths=prior_identities()
    all_sets=list(inherited)
    more=[KNOWN/stage/"audit/jobs.json" for stage in ("development","locked")]
    if include_smoke:
        more.append(OUT/"smoke/audit/jobs.json")
    for path in more:
        all_sets=[a|b for a,b in zip(all_sets,ids(read(path)),strict=True)]
    archive=ARCHIVE/"manifest.json"
    for scene in read(archive)["scenes"]:
        all_sets[0].add(scene["scene_id"])
        all_sets[1].add(scene["scene_id"])
        all_sets[2].update(scene["branches"].values())
        all_sets[3].add(tuple(scene["reset_jitter"]))
    return all_sets,paths+more+[archive]


def distinct(plans, grid=None, *, include_smoke=False):
    all_sets,paths=prior(include_smoke=include_smoke)
    for stage,sessions in plans.items():
        current=ids(sessions)
        n=STAGES[stage][1]
        if [len(values) for values in current]!=[n,n*COUNTS[stage]//(n*2),COUNTS[stage],n]:
            raise ValueError(f"Unexpected session, group, trial, or reset count for {stage}")
        all_sets=update_distinct(all_sets,current,stage)
    if grid is not None:
        scenes=grid["scenes"]
        id_set={scene["scene_id"] for scene in scenes}
        current=(id_set,id_set,{tid for job in scenes for tid in job["branches"].values()},
                 {tuple(job["reset_jitter"]) for job in scenes})
        if [len(values) for values in current]!=[24,24,72,4]:
            raise ValueError("Unexpected pre-pickup scene, branch, or reset count")
        update_distinct(all_sets,current,"prepickup_eval")
    return paths


def update_distinct(prior_sets,current,name):
    for axis,a,b in zip(("session","group","trial","jitter"),prior_sets,current,strict=True):
        if a & b:
            raise ValueError(f"Repeated {axis} in {name}")
    return [a|b for a,b in zip(prior_sets,current,strict=True)]


def manifest(stage, mid, sessions):
    source=read(QUALIFICATION)
    verify(ROOT,source["source_sha256"])
    folder=OUT/stage
    for name in ("logs","audit","scoring"):
        (folder/name).mkdir(parents=True)
    data=dict(dataset=stage,count=COUNTS[stage],randomization_seed=STAGES[stage][0],
              session_order=[s["session_id"] for s in sessions],mid=mid,
              selection=dict(comparison=["OI","IO"]),capture=source["capture"],
              breakaway=source["breakaway"],contract=source["contract"])
    write(folder/"manifest.json",data)
    write(folder/"groups.json",groups(sessions))
    write(folder/"audit/jobs.json",sessions)
    write(folder/"manifest.sha256.json",seal(folder,["manifest.json","groups.json","audit/jobs.json"]))


def make_smoke():
    diagnosis=OUT/"diagnosis/archived_diagnosis.json"
    if not read(diagnosis)["verification"]["passed"]:
        raise ValueError("Stage 0 did not support launching smoke collection")
    plans={"smoke":design("smoke")}
    prior_paths=distinct(plans)
    manifest("smoke",None,plans["smoke"])
    paths=prior_paths+[QUALIFICATION]+[CODE/f"{name}.py" for name in ("common","collect","protocol","smoke","diagnose")]
    write(OUT/"smoke/freeze.json",dict(
        sources=seal(ROOT,[str(p.relative_to(ROOT)) for p in paths]),
        outputs=seal(OUT,["smoke/manifest.sha256.json","diagnosis/archived_diagnosis.json"]),
        criterion=dict(max_positive_top_y=340,min_negative_top_y=440,mid_top_y_target=365,
                       min_lifts=8,min_arrivals=8,min_readable=8)))


def make_expanded():
    smoke=read(OUT/"results/smoke.json")
    if not smoke["passed"]:
        raise ValueError("The smoke gate did not authorize expanded collection")
    mid=smoke["mid_hold_mm"]
    plans={stage:design(stage,mid) for stage in ("extra_train","dev_5hold")}
    grid=pickup_design()
    prior_paths=distinct(plans,grid,include_smoke=True)
    inherited=read(KNOWN/"splits.json")
    verify(KNOWN,{"splits.json":read(KNOWN/"precommit.json")["files_sha256"]["splits.json"]})
    old={new:inherited[key] for new,key in (("original_train","original_train"),
          ("original_development","original_development"),("existing_24_35_train","new_train"))}
    assert [len(set(v)) for v in old.values()]==[96,48,64]
    for values in old.values():
        for tid in values:
            verify(ROOT,inherited["inputs_sha256"][tid])
    splits=dict(old,**{stage:[job["trial_id"] for session in sessions for job in session["jobs"]]
                      for stage,sessions in plans.items()})
    write(OUT/"splits.json",splits)
    for stage,sessions in plans.items():
        manifest(stage,mid,sessions)
    write(OUT/"prepickup_eval.json",grid)
    files=["splits.json","prepickup_eval.json","results/smoke.json","smoke/freeze.json",
           *[f"{stage}/manifest.sha256.json" for stage in plans]]
    write(OUT/"precommit.json",dict(mid_hold_mm=mid,outputs=seal(OUT,files),
                                  sources=seal(ROOT,[str(p.relative_to(ROOT)) for p in prior_paths]),
                                  thresholds=dict(extra_readable=46,extra_arrived=46,physical_blocks=3,
                                                  full_model_blocks=3,old_brier=.08,min_reader_distance=.5,
                                                  adapter_cos=.95,adapter_mse=.08,adapter_min_distance=.5,
                                                  first_pass_seats=20,cell_seats=3,median_margin=.25)))


def load_stage(stage):
    frozen=read(OUT/("smoke/freeze.json" if stage=="smoke" else "precommit.json"))
    verify(OUT,frozen["outputs"])
    folder=OUT/stage
    verify(folder,read(folder/"manifest.sha256.json"))
    config=read(folder/"manifest.json")
    sessions=read(folder/"audit/jobs.json")
    if sessions!=design(stage,config["mid"]) or groups(sessions)!=read(folder/"groups.json"):
        raise ValueError(f"Stage differs from its approved design: {stage}")
    return folder,config,sessions


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("smoke","expanded"))
    args=parser.parse_args()
    log("protocol")
    if args.phase=="smoke":
        make_smoke()
    else:
        make_expanded()
