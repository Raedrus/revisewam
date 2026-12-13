"""Post-closure diagnostics only. Include every left far-lip long-base +32 branch."""
import numpy as np
from scipy.spatial.transform import Rotation

from tools.clearance_design_audit import table
from training.rack_skills import tip_pose
from training.revision_clearance.panel import Panel, read, verify, require, digest, PARENTS
from training.revision_clearance.replicate import Replication
from training.revision_qualification.protocol import Study


def detail(out, j):
    tid = j["branches"]["32"]
    t = j["traces"][2]
    gt = read(out / "audit/trials" / tid / "ground-truth.json")
    v = gt["verdict"]
    require(v["status"] == j["status"][2], "Different grading result")
    q = v["root_link_state_w"][3:7]
    pitch = Rotation.from_quat(q[1:] + q[:1]).as_euler("xyz", degrees=True)[1]
    excess = 1000 * (v["footprint_xy_bounds_m"][1][0] - gt["seat_geometry"]["upper_xy_m"][0])
    with np.load(out / "audit/instrumentation" / tid / "sensors.npz") as logged:
        tip = tip_pose(logged["q_place"][t["descent_commands"]])[0]
    axis = np.asarray(t["rack_axis"])
    target = np.asarray(t["nest_xy"]) + .001 * t["correction_mm"] * axis/np.linalg.norm(axis)
    err = 1000 * (tip[:2] - target)
    require(abs(np.linalg.norm(err)-t["decision_xy_error_mm"]) < 1e-5, "Wrong descent tick")
    return dict(study=out.name, block=j["reset"], trial_id=tid, body_mm=j.get("body_mm", 142),
                x_jitter_mm=j["reset_jitter"][0], y_jitter_mm=j["reset_jitter"][1],
                yaw_jitter_deg=j["reset_jitter"][2], held_mm=j["outcomes"][2]["held_offset"],
                released=t["released"], decision_z_mm=t["decision_z_mm"], dx_mm=err[0], dy_mm=err[1],
                final_pitch_deg=pitch, spread_mm=v["bottom_height_spread_mm"], overhang_x_mm=excess,
                verdict=v["status"])


def main():
    records = []
    for s in (Study("coverage"), Study("guide"), Panel(), Replication()):
        out = s.out
        if s.name in PARENTS:
            verify(out, {"closed.json": PARENTS[s.name]})
        require(read(out/"closed.json")["evaluation"] == digest(out/"evaluated.sha256.json"), "Closure mismatch")
        verify(out, read(out/"evaluated.sha256.json"))
        entries = [detail(out, j) for j in read(out/"results/rows.json")
                   if j["side"]=="left" and j["lip"]=="far" and j.get("body_mm",142) > 104]
        require(sorted(r["block"] for r in entries) == [0,1,2], "Missing long-base trial")
        records.extend(sorted(entries, key=lambda r: r["block"]))
    table("terminal-pos32.csv", records)


if __name__=="__main__":
    main()
