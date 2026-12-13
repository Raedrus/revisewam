"""Separate, replay-only timing diagnostics from four verified repeat trajectories."""
import numpy as np
from scipy.spatial.transform import Rotation
from tools.clearance_design_audit import table, REPORT
from training.revision_clearance.panel import ROOT, read, require, digest, Panel
from training.revision_clearance.replicate import Replication


def main():
    results = []
    for study, label in [(Panel(),"design"), (Replication(),"replication")]:
        jobs = read(study.out/"results/rows.json")
        for condition, command in [("tight",32),("open",12)]:
            job, = [x for x in jobs if x["repeat"] and x["layout"]==condition]
            tid = job["branches"][str(command)]
            path = ROOT/"outputs/clearance-repeat-film-20261212"/f"{label}-{condition}"
            v = read(path/"comparison.json")
            require(v["trial"]==tid and v["source_seal"]==digest(study.out/"decisions.sha256.json"),
                    "Replay lineage mismatch")
            require(v["events"]==v["source_events"] and v["pickup_samples_identical"] and
                    v["terminal_identical"] and v["place_identical"] and
                    all(x==0 for key in ("delta_place","delta_enc") for x in v[key].values()),"Trace drift")
            a = np.load(path/"poses.npy",allow_pickle=False)
            t = job["traces"][[ -12,12,32].index(command)]
            require(t["released"] and a.shape==(v["frame_count"],17)
                    and np.array_equal(a[:,0],np.arange(len(a))),"Missing replay tick")
            start = t["arrival_tick"]-v["events"][0]
            release = t["decision_tick"]-v["events"][0]
            with np.load(study.out/"audit/instrumentation"/tid/"sensors.npz") as log:
                require(np.array_equal(a[start:start+len(log["ticks"]),1:10],log["q_place"]),
                        "Misaligned PLACE joints")
            gt = read(study.out/"audit/trials"/tid/"ground-truth.json")["verdict"]
            require(np.array_equal(a[-1,10:],gt["root_link_state_w"][:7]),"Final pose mismatch")
            pitch = Rotation.from_quat(a[:,[14,15,16,13]]).as_euler("xyz",degrees=True)[:,1]
            results.append(dict(study=label,condition=condition,trial_id=tid,command_mm=command,
                arrival_frame=start,decision_frame=release,arrival_pitch_deg=pitch[start],
                before_open_pitch_deg=pitch[release],final_pitch_deg=pitch[-1],
                final_spread_mm=gt["bottom_height_spread_mm"],status=gt["status"],
                poses_sha256=digest(path/"poses.npy")))
    table("repeat-timing.csv",results)


if __name__=="__main__":
    main()
