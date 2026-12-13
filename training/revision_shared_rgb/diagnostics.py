"""Descriptive sensor-only readback of the GRASP setpoint and PLACE tracking."""
import csv
from math import cos,sin,radians,hypot
from statistics import median
from .protocol import verify,read,OUT,ROOT,REPORT,MODES
from .sensors import table


def pickup(row,prefix):
    # GRASP uses tab center and normalized long axis. Its pickup height is fixed.
    theta=radians(float(row[prefix+"tab_yaw"]))
    c=int(row["command"])
    return (float(row[prefix+"tab_x"])+c*cos(theta),float(row[prefix+"tab_y"])+c*sin(theta))


def distance(row):
    a,b=pickup(row,"decision_"),pickup(row,"used_")
    return hypot(a[0]-b[0],a[1]-b[1])


def run():
    verify(ROOT,read(OUT/"measurements.json"))
    with (REPORT/"sensors.csv").open() as f:
        data=list(csv.DictReader(f))
    table("pickup.csv",[dict(trial=r["trial"],mode=r["mode"],condition=r["condition"],
          command=r["command"],pickup_xy_delta_mm=distance(r)) for r in data])
    out=[]
    for layout in ("all","IO","tight","open"):
        for mode in MODES:
            rows=[x for x in data if x["mode"]==mode and (layout=="all" or x["layout"]==layout)]
            for slot in ("all","0","1"):
                sub=[x for x in rows if slot=="all" or x["slot"]==slot]
                for k in ("tab_xy_mm","tab_xyz_mm","nest_xy_mm","pickup_xy_delta_mm","gap_mm","step90_mm"):
                    vals=[distance(x) for x in sub] if k=="pickup_xy_delta_mm" else [
                            float(x[k]) for x in sub if x[k]]
                    out.append(dict(layout=layout,mode=mode,slot=slot,metric=k,n=len(vals),
                                    median=median(vals) if vals else None,maximum=max(vals) if vals else None))
    table("sensor-summary.csv",out)


if __name__=="__main__":
    run()
