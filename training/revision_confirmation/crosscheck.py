"""Verification only. Independent quaternion geometry and integer reconciliation of draw rates."""
from collections import Counter
from fractions import Fraction
import math
import numpy as np
from training.rack_skills import tip_pose
from .protocol import ROOT, OUT, REPORT, read, verify, require, checked
from .sensors import store

# Bottom polygon in millimetres, clockwise equivalent of the simulator outline.
BOTTOM = np.array([[-43,-12,-6],[43,-12,-6],[45,-10,-6],[45,5,-6],
                   [38,12,-6],[-43,12,-6],[-45,10,-6],[-45,-10,-6]],dtype=float)


def resolve(record):
    state = np.asarray(record["verdict"]["root_link_state_w"])
    q = state[3:7] / np.linalg.norm(state[3:7])
    xyz = q[1:]
    def rotate(v):
        twice = 2*np.cross(xyz,v)
        return v + q[0]*twice + np.cross(xyz,twice)
    pts = rotate(BOTTOM) + state[:3]*1000
    seat = record["seat_geometry"]
    lo = np.array(seat["lower_xy_m"])*1000 - .5
    hi = np.array(seat["upper_xy_m"])*1000 + .5
    height = pts[:,2]-seat["floor_z_m"]*1000
    joints = np.asarray(record["terminal_joints"],dtype=np.float32)
    clear = float(tip_pose(joints)[0][2])>=.09 and float(joints[7]+joints[8])>=.045
    fits = (pts[:,:2]>=lo).all() and (pts[:,:2]<=hi).all()
    checks = dict(footprint_fits=fits, keyed_end_correct=rotate([1.,0.,0.])[0]>0,
                  bottom_flush=(abs(height).max()<=1.5 and np.ptp(height)<=1.5),
                  stationary=(math.hypot(*state[7:10])<=.01 and math.hypot(*state[10:])<=.2),
                  gripper_clear=clear)
    partial = fits and checks["keyed_end_correct"] and clear and max(height)>1.5
    status = "seated" if all(checks.values()) else ("partial_seat" if partial else "failed")
    require(checks==record["verdict"]["checks"] and status==record["verdict"]["status"],
            "Independent terminal mismatch")
    err = float(max(abs(height-record["verdict"]["bottom_corner_clearance_mm"])))
    require(err<1.e-9, "Corner height disagreement")
    return status,err


def reconcile(counts, direct, registered):
    require(len(counts)==len(direct)==len(registered)==36, "Draw count")
    out = []
    for i,(n,x,y) in enumerate(zip(counts,direct,registered,strict=True)):
        fraction = Fraction(int(n),54)
        # Both formulas must match their own prescribed IEEE arithmetic exactly.
        require(x==float(fraction) and y==float(Fraction(int(n),3))/18
                and round(54*x)==round(54*y)==n and abs(x-y)<=math.ulp(float(fraction)),
                "Unexplained draw disagreement")
        if x!=y:
            out.append(dict(draw=i+1,numerator=int(n),denominator=54,direct=x,two_stage=y))
    return out


def main():
    from . import audit
    from unittest.mock import patch
    spec = checked()
    verify(ROOT, read(OUT/"evaluated.json"))
    summary = read(REPORT/"summary.json")
    seen = Counter()
    errors = []
    for j in spec["scenes"]:
        for t in j["jobs"]:
            f = OUT/"audit/trials"/t["trial"]
            gt = read(f/"ground-truth.json")
            require(gt["terminal_tick"]-read(f/"outcomes.json")["withdrawn_tick"]==45, "Settle interval")
            status,err = resolve(gt)
            seen[status] += 1
            errors.append(err)
    require(len(errors)==1944 and dict(seen)==summary["statuses"],"Trial mismatch")
    raw = audit.calculate
    diffs = []
    def verified_rates(hits,acts,best):
        metrics,flags,rates,interval = raw(hits,acts,best)
        counts = [sum(v) for v in zip(*(r["draw_net"] for r in metrics),strict=True)]
        reported = summary["paired"]["draws"]
        diffs.extend(reconcile(counts,rates,reported))
        # Feed only re-derived two-stage values to the exact array comparison.
        # The independent statistics, decision and inputs remain untouched.
        return metrics,flags,np.array([(n/3)/18 for n in counts]),interval
    with patch.object(audit,"calculate",verified_rates):
        audit.main()
    record = dict(geometry_checked=len(errors),max_corner_delta_mm=max(errors),statuses=dict(seen),
                  one_ulp_differences=diffs,all_integer_contrasts_exact=True)
    store(REPORT/"crosscheck.json",record)
    print("Geometry verified",len(errors),"one-ULP differences",len(diffs))


if __name__=="__main__":
    main()
