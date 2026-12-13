"""Post-hoc timing comparison of two historical seats with the two tight repeats."""
import numpy as np
from scipy.spatial.transform import Rotation
from tools.clearance_design_audit import table
from training.revision_clearance.panel import ROOT, read, require, digest, Panel
from training.revision_clearance.replicate import Replication
from training.revision_qualification.protocol import Study


def main():
    out = ROOT/"outputs"
    film = out/"clearance-repeat-film-20261212"
    rows = []
    for study, path in [(Study("coverage"),out/"clearance-film-20261212/alternative"),
                        (Study("coverage"),film/"coverage-second"),
                        (Panel(),film/"design-tight"), (Replication(),film/"replication-tight")]:
        v = read(path/"comparison.json")
        tid = v["trial"]
        job, = [j for j in read(study.out/"results/rows.json") if j["branches"]["32"]==tid]
        require(job["side"]=="left" and job["lip"]=="far" and v["command"]==32
                and v["source_seal"]==digest(study.out/"decisions.sha256.json"), "Lineage mismatch")
        require(v["terminal_identical"] and v["place_identical"] and v["events"]==v["source_events"]
                and all(n==0 for k in ("delta_place","delta_enc") for n in v[k].values()), "Changed replay")
        t = job["traces"][2]
        a = np.load(path/"poses.npy",allow_pickle=False)
        start = t["arrival_tick"]-v["events"][0]
        require(t["released"] and np.array_equal(a[:,0],np.arange(len(a))),"Unaligned motion")
        with np.load(study.out/"audit/instrumentation"/tid/"sensors.npz") as log:
            require(np.array_equal(a[start:start+len(log["ticks"]),1:10],log["q_place"]),"PLACE drift")
        gt = read(study.out/"audit/trials"/tid/"ground-truth.json")
        require(np.array_equal(a[-1,10:],gt["verdict"]["root_link_state_w"][:7]),"Terminal pose mismatch")
        center_x = (gt["seat_geometry"]["lower_xy_m"][0]+gt["seat_geometry"]["upper_xy_m"][0])/2
        pitch = Rotation.from_quat(a[:,[14,15,16,13]]).as_euler("xyz",degrees=True)[:,1]
        for tick in [0,60,*range(70,81),t["descent_commands"]]:
            i = start+tick
            rows.append(dict(study=study.name,reset=job["reset"],trial_id=tid,verdict=job["status"][2],
                      descent_tick=tick,tab_dx_mm=1000*(a[i,10]-center_x),tab_z_mm=1000*a[i,12],
                      pitch_deg=pitch[i],poses_sha256=digest(path/"poses.npy")))
    require(len({r["trial_id"] for r in rows})==4,"Duplicate comparison")
    table("descent-comparison.csv",rows)


if __name__=="__main__":
    main()
