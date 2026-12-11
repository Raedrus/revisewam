"""Verify online-policy lineage, reward labels, action alignment, and paired physical results."""
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from .online_pickup import OUT, BASE, UPDATES, sha, read, write


def training_audit():
    from .grasp_native import rewards
    cfg=read(OUT/"protocol.json")
    archive_layouts={r["layout_id"] for r in read(BASE/"data/index.json")}
    geometries=lambda r:(*r["cube_offset_xy_m"],*r["pad_offset_xy_m"],r["wall_height_m"])
    train={geometries(r) for r in cfg["training_layouts"]}
    final={geometries(r) for r in cfg["final_layouts"]}
    assert len(final)==16 and train.isdisjoint(final)
    archive=[]
    for i,layout in enumerate(cfg["training_layouts"]):
        r=layout["round"]
        assert layout["layout_id"] in archive_layouts
        lineage=cfg["base_sha256"] if r==1 else read(OUT/"online"/f"round_{r-1:02}.json")["sha256"]
        for kind in ("home","near"):
            path=OUT/"experience"/f"{i:02}_{kind}.npz"
            with np.load(path) as f:
                assert f["checkpoint"].item()==lineage and f["reset"].item()==kind
                assert f["split"].item()=="train" and f["layout"].item()==layout["layout_id"]
                n=len(f["actions"])
                assert n==cfg[kind+"_train_ticks"] and f["rgb"].shape==(n+1,6,64,64)
                assert f["q"].shape==(n+1,9) and f["rgb"].dtype==np.uint8
                assert np.isfinite(f["q"]).all() and np.isfinite(f["actions"]).all() and abs(f["actions"]).max()<=1.
                assert set(np.unique(f["actions"][:,7])).issubset({-1.,1.})
                np.testing.assert_allclose(rewards(f),f["reward"],rtol=1.e-6,atol=1.e-6)
                archive.append(dict(file=path.name,layout=layout["layout_id"],round=r,reset=kind,
                                    collected_by_sha256=lineage,actions=n,return_sum=float(f["reward"].sum()),
                                    max_height=float(f["outcome_height"].max()),sha256=sha(path)))
    for arm in ("online","offline"):
        for i in range(1,cfg["rounds"]+1):
            record=read(OUT/arm/f"round_{i:02}.json")
            assert record["native_updates"]==UPDATES*i and record["extra_critic_updates"]==UPDATES*i//2
            assert record["new_transitions"]==(UPDATES*i if arm=="online" else 0)
            assert record["sha256"]==sha(OUT/arm/f"step_{UPDATES*i:05}.pt")
    write(OUT/"replay_audit.json",dict(training_actions=sum(e["actions"] for e in archive),episodes=len(archive),
        distinct_collection_checkpoints=len({e["collected_by_sha256"] for e in archive}),
        train_test_layouts_shared=len(train&final),files=archive))


def evaluation_audit():
    runs={}
    for arm in ("offline","online"):
        success={}
        for d in sorted((OUT/"evaluation"/arm/"native/final").glob("final_*")):
            if not d.is_dir():continue
            r=read(d/"result.json")
            rows=[json.loads(l) for l in (d/"trajectory.jsonl").open()]
            assert [x["tick"] for x in rows]==list(range(300))
            flag=[x["cube_z_m"]>.10 and x["relative_error_m"]<=.045 and max(x["joint_pos"][-2:])<.035 and
                  any(m&4 for m in x["contact_substeps"]) and not any(m&27 for m in x["contact_substeps"]) for x in rows]
            streak=max([sum(1 for _ in g) for k,g in groupby(flag) if k]+[0])
            success[d.name]=streak>=15
            assert success[d.name]==r["score"]["picked"] and all(flag[-15:])==r["score"]["retained_at_end"]
            assert r["rig"]["workspace_profile"]=="front_oblique" and r["rig"]["wrist_profile"]=="symmetric_v2"
            assert r["reference_prefix"] is False
            if d.name=="final_01":assert r["annotation_invariance"]==dict(r["annotation_invariance"],compared_controls=300,max_abs_joint_target_change=0.)
        assert len(success)==16
        runs[arm]=success
    keys=set(runs["online"])
    assert keys==set(runs["offline"])
    paired={f"online_{int(a)}_offline_{int(b)}":sum(runs["online"][k]==a and runs["offline"][k]==b for k in keys) for a in (False,True) for b in (False,True)}
    write(OUT/"physical_audit.json",dict(paired_outcomes=paired,verified_rollouts=32,verified_scored_actions=9600))

if __name__=="__main__":
    import sys
    {"replay":training_audit,"evaluation":evaluation_audit}[sys.argv[1]]()
