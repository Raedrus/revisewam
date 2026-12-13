"""Audit the failed pre-image setup and the unchanged final four simulator spawns."""
import math
from pathlib import Path
from .protocol import RUN, ROOT, OUT, REPORT, verify, checked, read, require, hashes, digest
from .sensors import store


def verify_setups(phases):
    spec = checked()
    verify(ROOT,read(RUN/"precision.json")["files"])
    fault = RUN/"setup-fault"
    j = spec["scenes"][212]
    require(digest(fault/f"capture-{j['scene_id']}.json")==digest(OUT/"interventions"/f"capture-{j['scene_id']}.json"),
            "Changed setup after pre-observation failure")
    require(read(next(fault.glob("capture-212-*.json")))["code"]==1,"Missing setup error")
    files = []
    matrix, full = [], []
    for j in spec["scenes"][212:]:
        sid = j["scene_id"]
        yaw = math.radians(j["reset_jitter"][2])
        for part in (["stop"] if j["support"]!="flat2" else ["stop","rear","support"]):
            for phase in phases:
                path = RUN/"heading"/f"{phase}-{sid}-{part}.json"
                files.append(path)
                rec = read(path)
                w,x,y,z = rec["quaternion"]
                unit = math.atan2(2*w*z,w*w-z*z)
                raw = math.atan2(rec["world_axis"][1],rec["world_axis"][0])
                measured = read(OUT/"audit/support"/f"{phase}-{sid}.json")[part]
                require(rec["unit_axis"]==measured["axis"] and x==y==0.
                    and abs(unit-yaw)<1e-9 and abs(raw-2*math.acos(w))<1e-10 and
                    digest(path)==digest(RUN/"heading"/f"capture-{sid}-{part}.json"),"Unexplained rotation")
                matrix.append(abs(raw-yaw))
                full.append(abs(unit-yaw))
    require(len(files)==10*len(phases), "Support record count")
    return dict(files=hashes(files), max_matrix_error_rad=max(matrix), max_quaternion_error_rad=max(full),
                indices=[212,213,214,215], starts=4, scheduled_degrees=.029, preserved_both=True)


if __name__=="__main__":
    stats = verify_setups(("capture","execute"))
    require((RUN/"precision.json").stat().st_mtime_ns<read(OUT/"decisions.json")["issued"],
            "Late precision check")
    store(REPORT/"heading.json",stats)
    print("Angular readback verified",stats["max_matrix_error_rad"],stats["max_quaternion_error_rad"])
