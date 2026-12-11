"""Summarize native execution and the separately parameterized task-space comparison."""
from collections import Counter
import hashlib
import json
import statistics
from pathlib import Path
import subprocess

from .grasp_collect import ROOT


def read(path):
    return json.loads(path.read_text())


def verify(run, mode, split):
    p=run/mode/split
    summary=read(p/"summary.json")
    rows=[]
    for result in sorted(p.glob("*/result.json")):
        r=read(result)
        assert r["split"]==split and r["mode"]==mode and r["ticks"]==300
        assert r["reference_prefix"] == (split=="aligned")
        trace=[json.loads(l) for l in (result.parent/"trajectory.jsonl").open()]
        assert [t["tick"] for t in trace]==list(range(300))
        s=r["score"]
        assert len(trace)==300
        rows.append(dict(layout=r["layout"],picked=s["picked"],retained=s["retained_at_end"],
                         wall=int(s["cube_wall"] or s["gripper_wall"]),
                         min_grasp_center_gap_m=min(t["relative_error_m"] for t in trace),
                         closed_command_count=sum(t["joint_target"][7]<.02 for t in trace),
                         peak_cube_z_m=s["peak_cube_z_m"]))
        if "annotation_invariance" in r:
            assert r["annotation_invariance"]["compared_controls"]==300
            assert r["annotation_invariance"]["max_abs_joint_target_change"]==0.
    assert len(rows)==summary["layouts"] and sum(r["picked"] for r in rows)==summary["scored"]["picked"]
    video=p/summary["representative_video"]
    assert int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_entries","stream=nb_read_frames","-of","csv=p=0",str(video)]))==300
    gaps=[100*r["min_grasp_center_gap_m"] for r in rows]
    closed=[r["closed_command_count"] for r in rows]
    return dict(n=len(rows),pickups=sum(r["picked"] for r in rows),retained=sum(r["retained"] for r in rows),
                min_grasp_gap_cm=[min(gaps),statistics.median(gaps),max(gaps)],closed_commands_per_trial_range=[min(closed),max(closed)],
                video=str(video),per_layout=rows)


def main():
    base=ROOT/"outputs/grasp_round3"
    audit=read(base/"data/archive_integrity.json")
    sel=read(base/"eval/native_selection.json")
    step=sel["selected_step"]
    checkpoint=base/f"native/paired_pickup/step_{step}.pt"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==sel["checkpoint_sha256"]
    nrun=base/f"eval/n{step}"
    native=verify(nrun,"native","final")
    aligned=verify(nrun,"native","aligned") if (nrun/"native/aligned/summary.json").exists() else None
    cbase=base/"eval/taskspace"
    compare=verify(cbase,"outcome_mpc","final")
    assert [r["layout"] for r in native["per_layout"]]==[r["layout"] for r in compare["per_layout"]]
    controls={m:read(cbase/m/"dev/summary.json")["scored"] for m in ("outcome_mpc","constant","inverted")}
    result=dict(selected=sel,data={k:v for k,v in audit.items() if k!="archives"},native_final=native,native_aligned=aligned,
                task_space_final=compare,task_space_development=controls)
    (base/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

if __name__=="__main__":
    r=main()
    print([(k, None if r[k] is None else [r[k]["n"],r[k]["pickups"]]) for k in ("native_final","native_aligned","task_space_final")])
