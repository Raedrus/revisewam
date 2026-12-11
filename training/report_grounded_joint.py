"""Independently rescore the frozen baseline, full model and control trajectories."""
from itertools import groupby
import json
from pathlib import Path
import statistics
import subprocess

from .online_pickup import read,sha,write,ROOT

OUT=ROOT/"outputs/grasp_grounded_round5"
PANELS=(("v1","dev",6),("no_native_value","dev",6),("fixed_hold_probability","dev",6),
        ("original","final",16),("v1","final",16))

def audit(tag,split,count):
    directory=OUT/"evaluation"/tag/"native"/split
    rows=[]
    for i in range(count):
        layout=f"{split}_{i+1:02}";folder=directory/layout
        r=read(folder/"result.json")
        t=[json.loads(l) for l in (folder/"trajectory.jsonl").open()]
        assert [x["tick"] for x in t]==list(range(300))
        flags=[]
        for x in t:
            contacts=x["contact_substeps"]
            flags.append(x["cube_z_m"]>.10 and x["relative_error_m"]<=.045 and max(x["joint_pos"][-2:])<.035
                         and any(m&4 for m in contacts) and not any(m&27 for m in contacts))
        longest=max([sum(1 for _ in vals) for truth,vals in groupby(flags) if truth]+[0])
        assert r["score"]["longest_sustained_ticks"]==longest and r["score"]["picked"]==(longest>=15)
        assert r["score"]["retained_at_end"]==all(flags[-15:]) and not r["reference_prefix"]
        assert r["rig"]["workspace_profile"]=="front_oblique" and r["rig"]["wrist_profile"]=="symmetric_v2"
        assert r["layout"]==layout and r["ticks"]==300
        if i==0:
            assert r["annotation_invariance"]["compared_controls"]==300 and r["annotation_invariance"]["max_abs_joint_target_change"]==0.
        actual=int(subprocess.check_output(["ffprobe","-v","error","-threads","1","-select_streams","v:0","-count_frames","-show_entries","stream=nb_read_frames","-of","csv=p=0",str(folder/"video.mp4")]))
        assert actual==300
        rows.append(dict(layout=layout,**r["score"]))
    return dict(layouts=count,picked=sum(r["picked"] for r in rows),held_at_end=sum(r["retained_at_end"] for r in rows),
                gripper_wall=sum(r["gripper_wall"] for r in rows),cube_wall=sum(r["cube_wall"] for r in rows),
                median_contiguous_hold_s=statistics.median(r["longest_sustained_ticks"] for r in rows)/30,
                terminal_height_cm_range=[100*min(r["terminal_cube_z_m"] for r in rows),100*max(r["terminal_cube_z_m"] for r in rows)],individual=rows)

def main():
    select=read(OUT/"final_selection.json")
    assert select["model_receipt_sha256"]==sha(OUT/"runs/v1/model.json")
    for f,ref in read(OUT/"runs/v1/model.json")["files"].items():assert sha(ROOT/f)==ref
    report={f"{tag}_{split}":audit(tag,split,n) for tag,split,n in PANELS}
    write(OUT/"results.json",report)
    print({k:(v["picked"],v["held_at_end"],v["layouts"]) for k,v in report.items()})

if __name__=="__main__":main()
