"""Audit matched training branches, fixed calibration and final layout isolation."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .grasp_collect import DATA, CACHE, OUT, ROOT


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def geometry(t):
    return (*t["cube_offset_xy_m"], *t["pad_offset_xy_m"], t["wall_height_m"])


def main():
    reads=lambda p:json.loads(p.read_text())
    idx=reads(OUT/"index.json")
    old={t["episode_id"]:t for t in reads(DATA/"plan.json")}
    eval_protocol=reads(ROOT/"outputs/grasp_round3/eval/protocol.json")
    eval_sets={s:{geometry(t) for t in eval_protocol["layouts"][s]} for s in ("dev","final")}
    geometry_union=set.union(*eval_sets.values())
    assert geometry_union.isdisjoint(geometry(t) for t in old.values())
    assert eval_sets["dev"].isdisjoint(eval_sets["final"])
    checks=[]
    sizes=Counter()
    successes=Counter()
    for eid in sorted({e["episode_id"] for e in idx}):
        orig=old[eid]
        assert orig["split"]=="train" and geometry(orig) not in geometry_union
        meta=reads(DATA/"episodes"/eid/"episode.json")
        assert meta["workspace_profile"]=="front_oblique" and meta["wrist_mount"]["profile"]=="symmetric_v2"
        np.testing.assert_allclose(meta["workspace_pos_m"],[.9791,-.2817,.4915],atol=1.e-5)
        rgb=np.load(CACHE/eid/"rgb.npy",mmap_mode="r")
        with np.load(CACHE/eid/"local.npz") as labels:
            baseq=labels["q"];basea=labels["action"]
        for e in [row for row in idx if row["episode_id"]==eid]:
            p=OUT/e["path"]
            with np.load(p) as f:
                assert f["mode"].item()==e["mode"] and f["layout_id"].item()==orig["layout_id"]
                t=int(f["fork_frame"])
                q=f["q"];r=f["rgb"];a=f["actions"]
                assert len(q)==len(r)==len(a)+1
                for key in ("actions","q","cube_pos_m","outcome_height","hand_pos_m","hand_quat_wxyz"):
                    assert np.isfinite(f[key]).all()
                np.testing.assert_array_equal(q[:t],baseq[:t])
                np.testing.assert_array_equal(r[:t],rgb[:t])
                np.testing.assert_allclose(a[:t-1],basea[1:t],atol=1.e-6)
                assert abs(a).max()<=1.00001 and set(np.unique(a[:,7])).issubset({-1.,1.})
                outcome=bool(f["outcome_held"][-1] and f["outcome_height"][-1]>.10)
                assert outcome==e["picked"]
                sizes[e["mode"]]+=1
                successes[e["mode"]]+=outcome
                checks.append(dict(path=e["path"],sha256=hash_file(p),prefix_frames=t,physical_error=float(f["max_prefix_error"])))
    report=dict(layouts=len({r["layout_id"] for r in idx}),branches=len(idx),counts=dict(sizes),picked=dict(successes),
                data_index_sha256=hash_file(OUT/"index.json"),layout_overlap=0,
                verified_prefix_image_joint_frames=sum(r["prefix_frames"] for r in checks),
                maximum_physical_prefix_error=max(r["physical_error"] for r in checks),archives=checks)
    (OUT/"archive_integrity.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="archives"})

if __name__=="__main__":
    main()
